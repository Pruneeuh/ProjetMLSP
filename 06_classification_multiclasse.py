"""Étape 6 : classification 4 classes (témoin, dépression, schizophrénie, anxiété) avec
harmonisation dans les plis, contrôles de l'effet de site, permutations et leave-one-dataset-out.

Entrée  : sorties/04_fusion/<date>/ (la plus récente, ou --fusion <dossier>)
Sortie  : sorties/06_multiclasse/<date>/
    multiclasse_metriques.csv, multiclasse_resume.csv, predictions_test.csv
    cv_train_metriques.csv, cv_train_resume.csv, cv_train_predictions.csv (--validation-croisee)
    matrice_confusion_<modèle>__<harmonisation>.png  (4 classes + témoins séparés par base)
    controle_site_metriques.csv, controle_site_resume.csv, controle_site_temoins.png
    permutations.csv, lodo_metriques.csv, lodo_resume.csv
    modeles/ et modeles.json modèles principaux ajustés et provenance pour l'étape 09
    controle_multiclasse.json

  1. Harmonisation (--harmonisations zscore filtrage coral filtrage_coral), toujours ajustée DANS
     chaque pli sur les seuls témoins d'entraînement ; « aucune » sert de référence.
  2. Modèles : référence majoritaire, régression logistique, MLP, SVM, kNN, forêt, LDA,
     XGBoost, LightGBM, référence amplitude (log écart-type).
     Recherche imbriquée groupée par défaut ; --sans-tuning pour la désactiver.
  3. Évaluation sur le test groupé de 04 (environ 20 %) ; probabilités des fenêtres moyennées
     par sujet. Les répétitions utilisent le même test et changent la graine ;
     exactitude équilibrée, F1 macro, AUC un-contre-tous, Brier, rappel par classe, part des
     témoins de chaque base reconnus comme témoins.
  4. Contrôles de site et permutations en validation croisée sur les seuls sujets train :
     (a) prédire la base d'origine, tous les sujets, avant / après harmonisation ;
     (b) prédire la base des TÉMOINS seulement (hasard = 33 % si le site est neutralisé).
         Après z-score, la régression logistique y est au hasard PAR CONSTRUCTION ; le MLP
         (et XGBoost) testent ce qui reste (dispersion, covariance, forme des distributions) ;
     (c) tests de permutation : globale (toutes étiquettes mélangées) et intra-base
         (témoins/patients mélangés dans chaque base : le site reste, le trouble disparaît).
         Le « gain sur nul » intra-base est l'apport lié au trouble au-delà du site.
  5. Leave-one-dataset-out sur train seulement : trouble contre témoin, entraînement sur 2 bases, test sur la 3e ;
     base test harmonisée sur une partie de ses témoins (exclus de l'évaluation) ou sur tous
     ses sujets sans étiquette.

Usage :
    python 06_classification_multiclasse.py
    python 06_classification_multiclasse.py --profil-tuning quick --permutations 200
    python 06_classification_multiclasse.py --harmonisations zscore coral --coral-composantes 10
    python 06_classification_multiclasse.py --sans-permutations --sans-lodo --repetitions 3   # rapide
    python 06_classification_multiclasse.py --caracteristiques etendues_puissances
    python 06_classification_multiclasse.py --tache binaire-combine --plis 5 --plis-internes 4 --shap

Dépendances : numpy pandas scipy scikit-learn matplotlib xgboost lightgbm
"""
import argparse
import sys
import time
from pathlib import Path
from runpy import run_path

RAPIDS_ACTIF = False
if __name__ == "__main__" and "--rapids" in sys.argv and "--cpu" not in sys.argv:
    from gpu_setup import enable_cuml_accel
    RAPIDS_ACTIF = enable_cuml_accel()

from eeg_tuning import detect_devices, predict_proba, tune_and_fit

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, recall_score

import eeg_harmonisation as eh
from eeg_config import BASES, CLASS_OF_BASE, CLASSES, GRAINE
from eeg_donnees import dossier_fusion_defaut
from eeg_fenetres import charger_fenetres, evaluer_cv_train, moyenner_sujets, plis_groupes
from eeg_modeles_sauvegardes import ecrire_manifeste, empreintes_fusion, sauvegarder_modele
from eeg_reprise import Reprise
from eeg_utils import (Compteur, arguments_dict, ecrire_json, entete, fmt_table, log,
                       multiclass_scores, nouveau_dossier, p_valeur_permutation, plot_confusion, plt_agg,
                       require, scores_binaires, summarise, versions, xgboost_disponible)


def tuned_model(nom, x, y, groups, strata, bases, ref, method, seed, args):
    return tune_and_fit(nom, x, y, groups, strata, seed, args.devices, args.profil_tuning,
                        args.plis_internes, args.tirages_tuning, bases=bases, reference=ref,
                        harmonisation=method, enabled=not args.sans_tuning, fixed_c=args.c,
                        fixed_mlp_layers=args.mlp_couches, fixed_mlp_alpha=args.mlp_alpha)


def cross_val_proba(y, folds, x, bases, ref, groups, strata, method, nom, n_classes, seed, args,
                    tuning=None, context=None, modeles=None):
    proba = np.zeros((len(y), n_classes))
    fold_id = np.zeros(len(y), dtype=int)
    n_variables = None
    for k, (tr, te) in enumerate(folds, 1):
        model, result = tuned_model(nom, x[tr], y[tr], groups[tr], strata[tr],
                                    bases[tr], ref[tr], method, seed, args)
        x_tr, x_te = eh.harmonise(x[tr], x[te], bases[tr], bases[te], ref[tr], method)
        model.fit(x_tr, y[tr])
        if modeles is not None:
            modeles.append(model)
        proba[te] = predict_proba(model, x_te, n_classes)
        fold_id[te] = k
        if n_variables is None:
            n_variables = x_tr.shape[1]
        if tuning is not None and result["best_params"]:
            tuning.append({**context, "pli": k, **result})
    return proba, fold_id, n_variables


def spec_id(spec):
    return f"{spec['modele']}__{spec['harmonisation']}"


def strates(meta):
    return pd.Categorical(meta["base"], BASES).codes * 2 + meta["label_binaire"].to_numpy()


# --------------------------------------------------------------------------- analyses
def main_analysis(x_by_feat, meta, args, specs, tuning, holdout=False, sauvegarde=None):
    if "subject_id" not in meta:
        meta = meta.assign(subject_id=meta.index)
    y = meta["classe"].to_numpy()
    bases = meta["base"].to_numpy()
    groups = meta["groupe"].to_numpy()
    strata = strates(meta)
    ref = y == 0
    labels = list(range(len(CLASSES)))
    rows, preds = [], []
    confusion = {spec_id(s): np.zeros((len(CLASSES), len(CLASSES)), dtype=int) for s in specs}
    detail = {spec_id(s): np.zeros((len(BASES) + 3, len(CLASSES)), dtype=int) for s in specs}
    for rep in range(args.repetitions):
        seed = args.graine + rep
        if holdout:
            folds = [(np.flatnonzero(meta["partition"].eq("train")),
                      np.flatnonzero(meta["partition"].eq("test")))]
        else:
            folds = plis_groupes(strata, groups, args.plis, seed)
        for spec in specs:
            t0 = time.time()
            key = (spec["caracteristiques"], spec["harmonisation"])
            checkpoint = sauvegarde.get("reprise") if sauvegarde is not None else None
            cle = ["principal", spec["modele"], key[0], key[1], rep + 1]
            saved = checkpoint.charger(cle) if checkpoint else None
            if saved is None:
                modeles = [] if sauvegarde is not None and key[0] == "entropies" and spec["modele"] != "reference_majoritaire" else None
                choix = []
                proba, fold_id, n_variables = cross_val_proba(
                    y, folds, x_by_feat[key[0]], bases, ref, groups, strata, key[1], spec["kind"],
                    len(CLASSES), seed, args, choix,
                    dict(tache="multiclasse", modele=spec["modele"], harmonisation=key[1], repetition=rep + 1),
                    modeles)
                record = (sauvegarder_modele(sauvegarde["out"], "multiclasse", spec["modele"],
                                             key[1], rep + 1, modeles[0]) if modeles is not None else None)
                saved = (proba, fold_id, n_variables, choix, record)
                if checkpoint:
                    checkpoint.enregistrer(cle, saved, [record["fichier"]] if record else [])
            proba, fold_id, n_variables, choix, record = saved
            tuning.extend(choix)
            if record is not None:
                sauvegarde["modeles"].append(record)
            evaluate = np.concatenate([te for _, te in folds])
            participants, p = moyenner_sujets(meta.iloc[evaluate], y[evaluate], proba[evaluate])
            yt = participants["classe"].to_numpy()
            bt = participants["base"].to_numpy()
            row, pred = multiclass_scores(yt, p, labels)
            for c, cname in enumerate(CLASSES):
                row[f"rappel_{cname}"] = recall_score(yt == c, pred == c, zero_division=0)
            for b in BASES:
                row[f"temoins_{b}_bien_classes"] = float(np.mean(pred[(yt == 0) & (bt == b)] == 0))
            row["nombre_variables"] = n_variables
            rows.append(dict(tache="multiclasse", modele=spec["modele"], harmonisation=spec["harmonisation"],
                             repetition=rep + 1, **row))
            sid = spec_id(spec)
            confusion[sid] += confusion_matrix(yt, pred, labels=labels)
            row_id = np.where(yt == 0, pd.Categorical(bt, BASES).codes, len(BASES) - 1 + yt)
            np.add.at(detail[sid], (row_id, pred), 1)
            fold_per_subject = pd.Series(fold_id[evaluate], index=meta.iloc[evaluate]["subject_id"]).groupby(level=0).first()
            preds.append(pd.DataFrame({
                "tache": "multiclasse", "harmonisation": spec["harmonisation"], "modele": spec["modele"],
                "repetition": rep + 1, "subject_id": participants.index, "base": bt,
                "groupe": participants["groupe"], "pli": fold_per_subject.reindex(participants.index).to_numpy(),
                "classe": yt, "prediction": pred, **{f"proba_{c}": p[:, i] for i, c in enumerate(CLASSES)}}))
            if rep == 0:
                log(f"  {spec['modele']:<26s} {spec['harmonisation']:<15s} répétition 1 : "
                    f"{row['exactitude_equilibree']:.3f} ({time.time() - t0:.1f} s)")
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True), confusion, detail


def validation_croisee_train(x_by_feat, meta, args, specs, reprise):
    y = meta["classe"].to_numpy()
    bases = meta["base"].to_numpy()
    groups = meta["groupe"].to_numpy()
    strata = strates(meta)
    metrics_all, predictions_all = [], []
    for spec in specs:
        x = x_by_feat[spec["caracteristiques"]]

        def predire(tr, va):
            log(f"  {spec['modele']} [{spec['harmonisation']}] : ajustement du pli externe "
                f"({len(va)} fenêtres validation)")
            p, _, _ = cross_val_proba(y, [(tr, va)], x, bases, y == 0, groups, strata,
                                      spec["harmonisation"], spec["kind"], len(CLASSES),
                                      args.graine, args)
            return p[va]

        metrics, predictions = evaluer_cv_train(
            meta, y, strata, args.plis, args.graine, list(range(len(CLASSES))), predire, reprise,
            ["cv_train", spec["modele"], spec["caracteristiques"], spec["harmonisation"]])
        for frame in (metrics, predictions):
            frame["tache"] = "multiclasse"
            frame["modele"] = spec["modele"]
            frame["harmonisation"] = spec["harmonisation"]
            frame["caracteristiques"] = (args.caracteristiques if spec["caracteristiques"] == "entropies"
                                        else spec["caracteristiques"])
        metrics_all.append(metrics)
        predictions_all.append(predictions)
        log(f"  {spec['modele']} [{spec['harmonisation']}] : exactitude équilibrée hors pli regroupée "
            f"{metrics.loc[metrics.pli.eq(0), 'exactitude_equilibree'].iloc[0]:.3f}")
    return pd.concat(metrics_all, ignore_index=True), pd.concat(predictions_all, ignore_index=True)


def site_controls(x_by_feat, meta, args, kinds, reprise=None):
    """(a) tous les sujets et (b) témoins seulement : prédire la base d'origine."""
    rows = []
    base_codes = pd.Categorical(meta["base"], BASES).codes.astype(int)
    methods = ["aucune"] + args.harmonisations
    for population in ["tous_les_sujets", "temoins_seulement"]:
        mask = np.ones(len(meta), bool) if population == "tous_les_sujets" else meta["classe"].eq(0).to_numpy()
        y = base_codes[mask]
        bases = meta["base"].to_numpy()[mask]
        groups = meta["groupe"].to_numpy()[mask]
        lab = meta["label_binaire"].to_numpy()[mask]
        strata = y * 2 + lab
        ref = lab == 0
        t0 = time.time()
        for rep in range(args.repetitions):
            seed = args.graine + rep
            folds = plis_groupes(strata, groups, args.plis, seed)
            for feat in ["entropies", "amplitude"]:
                for method in methods:
                    for kind in kinds:
                        cle = ["site", population, feat, method, kind, rep + 1]
                        result = reprise.charger(cle) if reprise else None
                        if result is None:
                            proba, _, _ = cross_val_proba(y, folds, x_by_feat[feat][mask], bases, ref,
                                                          groups, strata, method, kind, len(BASES), seed, args)
                            participants, p = moyenner_sujets(meta.loc[mask], y, proba)
                            row, _ = multiclass_scores(participants["classe"], p, list(range(len(BASES))))
                            result = dict(population=population, caracteristiques=feat, harmonisation=method,
                                          modele=kind, repetition=rep + 1, **row)
                            if reprise:
                                reprise.enregistrer(cle, result)
                        rows.append(result)
        log(f"  {population} : {time.time() - t0:.0f} s")
    return pd.DataFrame(rows)


def permute_labels(meta, rng, mode):
    """Permutation au niveau des groupes (un sujet = une étiquette)."""
    g = meta.groupby("groupe").agg(base=("base", "first"), label=("label_binaire", "first"))
    if mode == "globale":
        cls = np.where(g["label"].eq(1), g["base"].map(CLASS_OF_BASE), 0)
        new_cls = pd.Series(rng.permutation(cls), index=g.index)
        classe = meta["groupe"].map(new_cls).to_numpy()
        lab = (classe != 0).astype(int)
    else:
        new_lab = g.groupby("base")["label"].transform(
            lambda s: pd.Series(rng.permutation(s.to_numpy()), index=s.index))
        lab = meta["groupe"].map(new_lab).to_numpy()
        classe = np.where(lab == 1, meta["base"].map(CLASS_OF_BASE), 0)
    return classe.astype(int), lab.astype(int)


def permutation_tests(x_by_feat, meta, args, observed, specs, reprise=None):
    rows = []
    bases = meta["base"].to_numpy()
    groups = meta["groupe"].to_numpy()
    base_codes = pd.Categorical(bases, BASES).codes
    labels = list(range(len(CLASSES)))
    for spec in specs:
        for mode in ["globale", "intra_base"]:
            rng = np.random.default_rng(args.graine)   # mêmes permutations pour chaque modèle
            t0 = time.time()
            scores = []
            for i in range(args.permutations):
                classe, lab = permute_labels(meta, rng, mode)
                cle = ["permutation", spec["modele"], spec["caracteristiques"], spec["harmonisation"], mode, i]
                repeat_scores = reprise.charger(cle) if reprise else None
                if repeat_scores is None:
                    repeat_scores = []
                    for rep in range(args.repetitions):
                        seed = args.graine + rep
                        strata = base_codes * 2 + lab
                        try:
                            folds = plis_groupes(strata, groups, args.plis, seed)
                        except ValueError as exc:
                            log(f"    permutation {i + 1} ignorée : {exc}")
                            break
                        proba, _, _ = cross_val_proba(
                            classe, folds, x_by_feat[spec["caracteristiques"]], bases, classe == 0,
                            groups, strata, spec["harmonisation"], spec["kind"], len(CLASSES), seed, args)
                        participants, p = moyenner_sujets(meta, classe, proba)
                        repeat_scores.append(multiclass_scores(participants["classe"], p, labels)[0])
                    if reprise:
                        reprise.enregistrer(cle, repeat_scores)
                if len(repeat_scores) != args.repetitions:
                    continue
                scores.append(pd.DataFrame(repeat_scores).mean().to_dict())
            if not scores:
                raise ValueError(f"{spec['modele']} [{spec['harmonisation']}] : aucune permutation valide ({mode}).")
            perm = pd.DataFrame(scores)
            obs = observed.loc[(observed["modele"] == spec["modele"]) & (observed["harmonisation"] == spec["harmonisation"])]
            for metric in ["exactitude_equilibree", "f1_macro"]:
                o = obs[metric].mean()
                null = perm[metric].to_numpy()
                rows.append(dict(modele=spec["modele"], harmonisation=spec["harmonisation"], permutation=mode,
                                 metrique=metric, observe=o, moyenne_nulle=null.mean(),
                                 ecart_type_nul=null.std(ddof=1) if len(null) > 1 else np.nan,
                                 quantile_95_nul=np.quantile(null, 0.95), gain_sur_nul=o - null.mean(),
                                 p_valeur=p_valeur_permutation(o, null), n_permutations=len(null)))
            log(f"  {spec['modele']} [{spec['harmonisation']}] / {mode} : {len(perm)} permutations ({time.time() - t0:.0f} s)")
    return pd.DataFrame(rows)


def lodo(x_by_feat, meta, args, specs, reprise=None):
    rows = []
    bases = meta["base"].to_numpy()
    y = meta["label_binaire"].to_numpy()
    groups = meta["groupe"].to_numpy()
    for test_base in BASES:
        tr = bases != test_base
        te_all = ~tr
        for mode in ["calibration_temoins", "base_entiere"]:
            for rep in range(args.repetitions):
                seed = args.graine + rep
                rng = np.random.default_rng(seed)
                te = te_all.copy()
                if mode == "calibration_temoins":
                    # Une fraction des témoins de la base test sert à l'harmoniser et n'est PAS évaluée.
                    tg = np.unique(groups[te_all & (y == 0)])
                    n_cal = max(3, int(round(args.lodo_calibration * len(tg))))
                    cal = te_all & np.isin(groups, rng.choice(tg, size=min(n_cal, len(tg) - 1), replace=False))
                    te = te_all & ~cal
                    ref_tr, ref_test = y[tr] == 0, cal
                else:
                    # Sans étiquette : chaque base harmonisée sur tous ses sujets.
                    ref_tr, ref_test = np.ones(tr.sum(), bool), te_all
                cache = {}
                for spec in specs:
                    key = (spec["caracteristiques"], spec["harmonisation"])
                    cle = ["lodo", test_base, mode, rep + 1, spec["modele"], *key]
                    result = reprise.charger(cle) if reprise else None
                    if result is not None:
                        rows.append(result)
                        continue
                    if key not in cache:
                        x = x_by_feat[key[0]]
                        cache[key] = eh.harmonise(x[tr], x[te], bases[tr], bases[te], ref_tr, key[1],
                                                  ref_te_stats={test_base: x[ref_test]})
                    x_tr, x_te = cache[key]
                    model, _ = tuned_model(spec["kind"], x_by_feat[key[0]][tr], y[tr], groups[tr],
                                           strates(meta)[tr], bases[tr], ref_tr, key[1], seed, args)
                    model.fit(x_tr, y[tr])
                    proba = predict_proba(model, x_te, 2)
                    participants, p = moyenner_sujets(meta.loc[te], y[te], proba)
                    yt = participants["classe"].to_numpy()
                    row, pred = multiclass_scores(yt, p, [0, 1])
                    row["sensibilite"] = recall_score(yt, pred, zero_division=0)
                    row["specificite"] = recall_score(yt, pred, pos_label=0, zero_division=0)
                    result = dict(base_test=test_base, harmonisation_base_test=mode, modele=spec["modele"],
                                  harmonisation=spec["harmonisation"], repetition=rep + 1,
                                  n_test=len(yt), temoins_test=int((yt == 0).sum()), **row)
                    if reprise:
                        reprise.enregistrer(cle, result)
                    rows.append(result)
        log(f"  base test {test_base} : terminé")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures
def plot_confusions(confusion, detail, out):
    plt = plt_agg()
    paths = []
    detail_rows = [f"témoins {b}" for b in BASES] + ["dépression", "schizophrénie", "anxiété"]
    col_labels = ["témoin", "dépression", "schizo.", "anxiété"]
    for name in confusion:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.1]})
        plot_confusion(confusion[name], col_labels, col_labels, "Matrice 4 classes", None, ax=axes[0])
        plot_confusion(detail[name], detail_rows, col_labels, "Témoins séparés par base d'origine", None, ax=axes[1])
        modele, harm = name.split("__")
        fig.suptitle(f"{modele}, harmonisation {harm} : proportions par ligne (effectifs cumulés sur les répétitions)")
        fig.tight_layout()
        path = out / f"matrice_confusion_{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path.name)
    return paths


def plot_site_controls(site_summary, out):
    plt = plt_agg()
    d = site_summary.query("population == 'temoins_seulement'")
    methods = list(dict.fromkeys(d["harmonisation"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, feat in zip(axes, ["entropies", "amplitude"]):
        sub = d[d["caracteristiques"] == feat]
        models = list(dict.fromkeys(sub["modele"]))
        width = 0.8 / len(models)
        for i, m in enumerate(models):
            s = sub[sub["modele"] == m].set_index("harmonisation").reindex(methods)
            ax.bar(np.arange(len(methods)) + i * width - 0.4 + width / 2, s["exactitude_equilibree"],
                   width, yerr=s["exactitude_equilibree_std"].fillna(0), label=m, capsize=3)
        ax.axhline(1 / 3, color="black", linestyle="--", linewidth=1, label="hasard")
        ax.set_xticks(range(len(methods)), methods, rotation=20)
        ax.set_title(f"Témoins seulement, {feat}")
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Exactitude équilibrée (prédire la base)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Contrôle (b) : plus c'est proche du hasard, mieux l'effet de site est neutralisé")
    fig.tight_layout()
    fig.savefig(out / "controle_site_temoins.png", dpi=150)
    plt.close(fig)
    return "controle_site_temoins.png"


class RepriseCvBinaire:
    """Conserver les réglages associés aux prédictions de chaque pli externe."""

    def __init__(self, reprise, modele, reglages, out):
        self.reprise = reprise
        self.modele = modele
        self.reglages = reglages
        self.out = out
        self.choix = None

    def ajouter(self, cle, choix):
        self.reglages.append({"modele": self.modele, "pli": cle[-1], **choix})
        ecrire_json(self.out / "reglages_cv.json", self.reglages)

    def charger(self, cle):
        saved = self.reprise.charger(cle)
        if saved is None:
            return None
        self.ajouter(cle, saved["choix"])
        return saved["predictions"]

    def enregistrer(self, cle, predictions):
        require(self.choix is not None, "Réglages du pli absents.")
        self.reprise.enregistrer(cle, {"predictions": predictions, "choix": self.choix})
        self.ajouter(cle, self.choix)
        self.choix = None


def analyse_binaire_combine(ent, meta, finfo, fdir, empreintes, args):
    """Classification trouble/témoin sur les trois bases avec CV imbriquée sur train."""
    import joblib

    y = meta["label_binaire"].to_numpy(dtype=int)
    require(set(meta["base"]) == set(BASES) and set(y) == {0, 1},
            "Les trois bases et les deux étiquettes binaires sont nécessaires.")
    effectifs = meta.groupby(["partition", "base", "label_binaire"])["groupe"].nunique()
    for partition in ("train", "test"):
        for base in BASES:
            for label in (0, 1):
                require(effectifs.get((partition, base, label), 0) > 0,
                        f"Groupe absent : {partition}, {base}, étiquette {label}.")
    train = np.flatnonzero(meta["partition"].eq("train"))
    test = np.flatnonzero(meta["partition"].eq("test"))
    require(not set(meta["groupe"].iloc[train]) & set(meta["groupe"].iloc[test]),
            "Un groupe apparaît dans train et test.")
    x = ent.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    groups = meta["groupe"].to_numpy()
    strata = strates(meta)
    train_meta = meta.iloc[train].reset_index(drop=True)
    xt, yt, gt, st = x[train], y[train], groups[train], strata[train]
    modeles = ["reference_majoritaire", *args.modeles]
    out = nouveau_dossier("binaire_combine")
    options_reprise = argparse.Namespace(**{k: v for k, v in vars(args).items() if k != "cv_seulement"})
    reprise = Reprise("binaire_combine", options_reprise, empreintes, out)
    ecrire_json(out / "parametres.json", {
        "fusion": fdir, "caracteristiques": args.caracteristiques,
        "canaux_communs": finfo["canaux_communs"], "modeles": modeles,
        "profil_tuning": args.profil_tuning, "plis_externes": args.plis,
        "plis_internes": args.plis_internes, "graine": args.graine, "devices": args.devices,
        "harmonisation": "aucune", "partition": "partition_sujets.csv",
        "classes": {"0": "temoin", "1": "trouble"}, "shap": args.shap,
        "modeles_shap": args.modeles_shap if args.shap else [],
        "shap_fond": args.shap_fond, "shap_sujets": args.shap_sujets,
    })
    effectifs.rename("groupes").reset_index().to_csv(out / "effectifs.csv", index=False)
    log(f"Résultats : {out}")
    cv_metrics, cv_preds, cv_reglages = [], [], []
    for nom in modeles:
        cache = RepriseCvBinaire(reprise, nom, cv_reglages, out)

        def predire(tr, va):
            log(f"  CV {nom} : {len(va)} fenêtres de validation")
            model, cache.choix = tune_and_fit(
                nom, xt[tr], yt[tr], gt[tr], st[tr], args.graine, args.devices,
                profile=args.profil_tuning, inner_folds=args.plis_internes, draws=args.tirages_tuning)
            model.fit(xt[tr], yt[tr])
            return predict_proba(model, xt[va], 2)

        metrics, preds = evaluer_cv_train(train_meta, yt, st, args.plis, args.graine, [0, 1],
                                          predire, cache, ["binaire_combine_cv", nom])
        preds = preds.rename(columns={"proba_0": "proba_temoin", "proba_1": "proba_trouble"})
        for index, row in metrics.iterrows():
            subset = preds if row["pli"] == 0 else preds.loc[preds["pli"].eq(row["pli"])]
            for key, value in scores_binaires(subset["classe"], subset["prediction"]).items():
                metrics.loc[index, key] = value
        metrics.insert(0, "modele", nom)
        preds.insert(0, "modele", nom)
        cv_metrics.append(metrics)
        cv_preds.append(preds)
        pd.concat(cv_metrics, ignore_index=True).to_csv(out / "metriques_cv.csv", index=False)
        pd.concat(cv_preds, ignore_index=True).to_csv(out / "predictions_cv.csv", index=False)
    cv_all = pd.concat(cv_metrics, ignore_index=True)
    summarise(cv_all.loc[cv_all["pli"].ne(0)].drop(columns="pli"), ["modele"]).to_csv(
        out / "resume_cv.csv", index=False)
    if args.cv_seulement:
        log("CV terminée ; test et SHAP non exécutés (--cv-seulement).")
        log(f"SORTIE : {out}")
        return out

    metrics, per_base, predictions, reglages, records = [], [], [], [], []
    for nom in modeles:
        log(f"  Test final : {nom}")
        cle = ["binaire_combine_test", nom]
        saved = reprise.charger(cle)
        if saved is None:
            model, choix = tune_and_fit(
                nom, xt, yt, gt, st, args.graine, args.devices, profile=args.profil_tuning,
                inner_folds=args.plis_internes, draws=args.tirages_tuning)
            model.fit(xt, yt)
            p_fenetres = predict_proba(model, x[test], 2)
            record = (sauvegarder_modele(out, "binaire_combine", nom, "aucune", 1, model)
                      if nom != "reference_majoritaire" else None)
            saved = (p_fenetres, choix, record)
            reprise.enregistrer(cle, saved, [record["fichier"]] if record else [])
        p_fenetres, choix, record = saved
        if record:
            records.append(record)
        participants, p = moyenner_sujets(meta.iloc[test], y[test], p_fenetres)
        actual = participants["classe"].to_numpy()
        scores, pred = multiclass_scores(actual, p, [0, 1])
        scores.update(scores_binaires(actual, pred))
        tn, fp, fn, tp = confusion_matrix(actual, pred, labels=[0, 1]).ravel()
        metrics.append({"modele": nom, "n_sujets": len(actual), **scores,
                        "vrais_temoins": tn, "faux_troubles": fp,
                        "faux_temoins": fn, "vrais_troubles": tp})
        for base in BASES:
            mask = participants["base"].eq(base).to_numpy()
            base_scores, base_pred = multiclass_scores(actual[mask], p[mask], [0, 1])
            base_scores.update(scores_binaires(actual[mask], base_pred))
            per_base.append({"modele": nom, "base": base, "n_sujets": int(mask.sum()), **base_scores})
        pred_df = participants.reset_index()[["subject_id", "groupe", "base", "classe"]].copy()
        pred_df["modele"], pred_df["prediction"] = nom, pred
        pred_df["proba_temoin"], pred_df["proba_trouble"] = p[:, 0], p[:, 1]
        predictions.append(pred_df)
        reglages.append({"modele": nom, **choix})
        pd.DataFrame(metrics).to_csv(out / "metriques_test.csv", index=False)
        pd.DataFrame(per_base).to_csv(out / "metriques_par_base.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_csv(out / "predictions_test.csv", index=False)
        ecrire_json(out / "reglages.json", reglages)
    ecrire_manifeste(out, fdir, empreintes, arguments_dict(args), records)

    if args.shap:
        expliquer = run_path(str(Path(__file__).with_name("09_interpretabilite.py")))["expliquer_shap"]
        ecrire_json(out / "interpretabilite.json", {
            "tache": "binaire_combine", "fusion": fdir, "modeles": args.modeles_shap,
            "graine": args.graine, "shap_fond_max": args.shap_fond,
            "shap_sujets_max": args.shap_sujets, "partition_expliquee": "test",
            "methode": "SHAP absolu moyen par fenêtre puis par participant test ; modèles ajustés sur train.",
            "echelles": {"regression_logistique": "log-odds trouble", "foret_aleatoire": "probabilités par classe"},
        })
        results = []
        for nom in args.modeles_shap:
            log(f"  SHAP : {nom}")
            record = next(r for r in records if r["modele"] == nom)
            model = joblib.load(out / record["fichier"])
            result = expliquer(model, nom, xt, x[test], ent.columns, 2, args, args.graine,
                               meta.iloc[train]["subject_id"].to_numpy(),
                               meta.iloc[test]["subject_id"].to_numpy())
            result.insert(0, "modele", nom)
            result.insert(0, "tache", "binaire_combine")
            results.append(result)
            pd.concat(results, ignore_index=True).to_csv(out / "shap_valeurs.csv", index=False)
            top = result.loc[result["classe"].eq("trouble")].nlargest(20, "shap_abs_moyen").iloc[::-1]
            require(not top.empty, f"{nom} : aucune valeur SHAP pour la classe trouble.")
            plt = plt_agg()
            fig, ax = plt.subplots(figsize=(10, max(4, len(top) * 0.32)))
            ax.barh(top["variable"], top["shap_abs_moyen"])
            ax.set_xlabel("Importance SHAP absolue moyenne")
            ax.set_title(f"Classe trouble : {nom}")
            fig.tight_layout()
            fig.savefig(out / f"shap_{nom}.png", dpi=150)
            plt.close(fig)
    log(f"SORTIE : {out}")
    return out


# --------------------------------------------------------------------------- principal
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tache", choices=["multiclasse", "binaire-combine"], default="multiclasse",
                   help="Binaire combiné : toutes les bases, sans harmonisation, CV imbriquée puis test.")
    p.add_argument("--fusion", type=Path, default=None, help="Dossier de 04_fusion (défaut : le plus récent).")
    p.add_argument("--caracteristiques", choices=["classiques", "etendues", "entropies", "etendues_puissances"],
                   default="etendues_puissances",
                   help="Jeu de variables (défaut : entropies étendues, multiéchelles et puissances de 04).")
    p.add_argument("--harmonisations", nargs="+", choices=eh.HARMONISATIONS, default=eh.HARMONISATIONS)
    modeles = ["regression_logistique", "mlp", "svm", "svm_rbf", "knn",
               "foret_aleatoire", "lda", "xgboost", "lightgbm"]
    p.add_argument("--modeles", nargs="+", default=[m for m in modeles if m != "svm_rbf"], choices=modeles)
    p.add_argument("--xgboost", action="store_true", help="Ajouter XGBoost (paquet xgboost requis).")
    p.add_argument("--sans-tuning", action="store_true", help="Désactiver la recherche imbriquée.")
    p.add_argument("--profil-tuning", choices=["quick", "comprehensive"], default="comprehensive")
    p.add_argument("--plis-internes", type=int, default=None)
    p.add_argument("--tirages-tuning", type=int, default=None)
    calcul = p.add_mutually_exclusive_group()
    calcul.add_argument("--cpu", action="store_true", help="Désactiver les sondes GPU et utiliser le CPU.")
    calcul.add_argument("--rapids", action="store_true", help="Essayer RAPIDS pour les modèles compatibles.")
    p.add_argument("--coral-composantes", type=int, default=20)
    p.add_argument("--filtrage-fraction", type=float, default=0.5)
    p.add_argument("--filtrage-arbres", type=int, default=200)
    p.add_argument("--plis", type=int, default=5)
    p.add_argument("--validation-croisee", action="store_true",
                   help="CV complémentaire groupée sur train uniquement, avec réglage interne.")
    p.add_argument("--repetitions", type=int, default=3, help="Nombre de répétitions (défaut : 3).")
    p.add_argument("--permutations", type=int, default=0,
                   help="Nombre de permutations ; chacune répète la recherche imbriquée.")
    p.add_argument("--permutation-modeles", nargs="+", default=["regression_logistique"],
                   choices=modeles + ["reference_amplitude"])
    p.add_argument("--graine", type=int, default=GRAINE)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--mlp-couches", type=int, nargs="+", default=[16])
    p.add_argument("--mlp-alpha", type=float, default=1.0)
    p.add_argument("--lodo-calibration", type=float, default=0.5)
    p.add_argument("--sans-controles-site", action="store_true")
    p.add_argument("--sans-permutations", action="store_true")
    p.add_argument("--sans-lodo", action="store_true")
    p.add_argument("--reprendre", action="store_true", help="Réutiliser les calculs terminés compatibles.")
    p.add_argument("--sortie-entropies", action="store_true", help="Identifier le dossier de sortie comme entropies seules.")
    p.add_argument("--shap", action="store_true", help="En mode binaire combiné, expliquer les modèles sur test.")
    p.add_argument("--modeles-shap", nargs="+", choices=["regression_logistique", "foret_aleatoire"],
                   default=["regression_logistique", "foret_aleatoire"])
    p.add_argument("--shap-fond", type=int, default=20)
    p.add_argument("--shap-sujets", type=int, default=40)
    p.add_argument("--shap-echantillons", type=int, default=100)
    p.add_argument("--cv-seulement", action="store_true",
                   help="Mode binaire combiné : enregistrer la CV sans évaluer test ni calculer SHAP.")
    args = p.parse_args()
    if args.tache == "binaire-combine":
        if args.sans_tuning:
            p.error("Le mode binaire combiné exige le réglage imbriqué.")
        inutiles = {"--harmonisations", "--repetitions", "--permutations", "--permutation-modeles",
                    "--sans-controles-site", "--sans-permutations", "--sans-lodo", "--lodo-calibration",
                    "--coral-composantes", "--filtrage-fraction", "--filtrage-arbres", "--sortie-entropies"}
        fournis = sorted({arg.split("=")[0] for arg in sys.argv[1:]} & inutiles)
        if fournis:
            p.error("Options multiclasse non applicables au binaire combiné : " + ", ".join(fournis))
        args.plis_internes = 4 if args.plis_internes is None else args.plis_internes
        args.modeles = list(dict.fromkeys(args.modeles))
        args.modeles_shap = list(dict.fromkeys(args.modeles_shap))
        if args.shap and not set(args.modeles_shap) <= set(args.modeles):
            p.error("--modeles-shap doit contenir seulement des modèles sélectionnés dans --modeles.")
        if min(args.shap_fond, args.shap_sujets, args.shap_echantillons) < 1:
            p.error("--shap-fond, --shap-sujets et --shap-echantillons doivent être positifs.")
    elif args.shap or args.cv_seulement:
        p.error("--shap et --cv-seulement sont réservés au mode binaire-combine.")
    if args.sortie_entropies and args.caracteristiques != "entropies":
        p.error("--sortie-entropies exige --caracteristiques entropies.")
    if (args.plis < 2 or args.repetitions < 1 or args.permutations < 0
            or (args.plis_internes is not None and args.plis_internes < 2)
            or (args.tirages_tuning is not None and args.tirages_tuning < 1)):
        p.error("--plis >= 2, --repetitions >= 1, --permutations >= 0, --plis-internes >= 2, --tirages-tuning >= 1.")
    if not 0 < args.lodo_calibration < 1 or not 0 < args.filtrage_fraction < 1:
        p.error("--lodo-calibration et --filtrage-fraction entre 0 et 1 (exclus).")
    if args.xgboost and "xgboost" not in args.modeles:
        args.modeles.append("xgboost")
    if "xgboost" in args.modeles + args.permutation_modeles and not xgboost_disponible():
        p.error("xgboost demandé mais absent (pip install xgboost).")
    args.devices = {"xgboost": "cpu", "lightgbm": "cpu"} if args.cpu else detect_devices(args.modeles + args.permutation_modeles)
    args.rapids_actif = RAPIDS_ACTIF
    log(f"Calcul : XGBoost={args.devices['xgboost']}, LightGBM={args.devices['lightgbm']}; "
        + ("RAPIDS actif : voir ses journaux GPU/CPU." if RAPIDS_ACTIF else "autres modèles sur CPU."))
    args.harmonisations = list(dict.fromkeys(args.harmonisations))
    eh.configurer(args)

    start = time.time()
    try:
        args.fusion = args.fusion or dossier_fusion_defaut()
        require(args.fusion is not None, "Aucune fusion trouvée ; lancer 04.")
        empreintes = empreintes_fusion(args.fusion, ["fusion.json", "partition_sujets.csv", "fenetres_communes.csv"])
        ent, amp, meta, finfo, fdir = charger_fenetres(args.fusion, choix=args.caracteristiques)
        common = finfo["canaux_communs"]
    except (OSError, ValueError) as exc:
        p.exit(1, f"Chargement arrêté : {exc}\n")
    if args.tache == "binaire-combine":
        try:
            analyse_binaire_combine(ent, meta, finfo, fdir, empreintes, args)
        except (OSError, ValueError) as exc:
            p.exit(1, f"Analyse binaire combinée arrêtée : {exc}\n")
        return
    x_by_feat = {"entropies": ent.to_numpy(float), "amplitude": amp.to_numpy(float)}

    entete("CLASSIFICATION MULTI-CLASSE AVEC HARMONISATION")
    log(f"Fusion : {fdir}")
    log(f"Canaux communs ({len(common)}) : {', '.join(common)}")
    counts = meta["classe"].value_counts().sort_index()
    log("Fenêtres par classe : " + ", ".join(f"{i}={CLASSES[i]} ({counts.get(i, 0)})" for i in range(len(CLASSES))))
    log(f"Variables : {ent.shape[1]} ({args.caracteristiques}), {amp.shape[1]} amplitudes de référence")
    log("Dans les contrôles de site, « entropies » désigne le jeu de variables sélectionné.")
    log(f"Harmonisations : {', '.join(args.harmonisations)} (+ « aucune ») ; modèles : {', '.join(args.modeles)}")
    log("Validation : partition 80/20 groupée de 04 ; test évalué par sujet après moyenne des fenêtres. "
        "Harmonisation et tuning ajustés sur train seulement.")

    specs = [dict(modele="reference_majoritaire", caracteristiques="entropies", kind="reference_majoritaire",
                  harmonisation=args.harmonisations[0])]
    for h in args.harmonisations:
        specs += [dict(modele=k, caracteristiques="entropies", kind=k, harmonisation=h) for k in args.modeles]
        specs.append(dict(modele="reference_amplitude", caracteristiques="amplitude", kind="regression_logistique",
                          harmonisation=h))
    specs += [dict(modele="regression_logistique", caracteristiques="entropies", kind="regression_logistique",
                   harmonisation="aucune"),
              dict(modele="reference_amplitude", caracteristiques="amplitude", kind="regression_logistique",
                   harmonisation="aucune")]
    out = nouveau_dossier("multiclasse", suffixe="entropies" if args.sortie_entropies else "")
    figures, site_summary, perm, lodo_summary = [], None, None, None
    tuning = []
    try:
        reprise = Reprise("multiclasse", args, empreintes, out)
        sauvegarde = {"out": out, "modeles": [], "reprise": reprise}
        log("\n[1/4] Classification 4 classes")
        metrics, preds, confusion, detail = main_analysis(
            x_by_feat, meta, args, specs, tuning, holdout=True, sauvegarde=sauvegarde)
        summary = summarise(metrics, ["tache", "harmonisation", "modele"])
        metrics.to_csv(out / "multiclasse_metriques.csv", index=False)
        summary.to_csv(out / "multiclasse_resume.csv", index=False)
        preds.to_csv(out / "predictions_test.csv", index=False)
        if tuning:
            pd.DataFrame(tuning).to_csv(out / "hyperparametres_par_pli.csv", index=False)
        figures += plot_confusions(confusion, detail, out)

        train_mask = meta["partition"].eq("train").to_numpy()
        train_meta = meta.loc[train_mask].reset_index(drop=True)
        train_x = {key: value[train_mask] for key, value in x_by_feat.items()}
        if args.validation_croisee:
            log(f"\nCV complémentaire : {args.plis} plis groupés sur train uniquement")
            cv_metrics, cv_preds = validation_croisee_train(train_x, train_meta, args, specs, reprise)
            cv_metrics.to_csv(out / "cv_train_metriques.csv", index=False)
            summarise(cv_metrics.loc[cv_metrics.pli.ne(0)].drop(columns="pli"),
                      ["tache", "modele", "harmonisation", "caracteristiques"]).to_csv(
                          out / "cv_train_resume.csv", index=False)
            cv_preds.to_csv(out / "cv_train_predictions.csv", index=False)
        if not args.sans_controles_site:
            log("\n[2/4] Contrôles de site en validation croisée sur train seulement")
            kinds = [k for k in ["regression_logistique", "mlp", "xgboost"] if k in args.modeles] or ["regression_logistique"]
            site = site_controls(train_x, train_meta, args, kinds, reprise)
            site_summary = summarise(site, ["population", "caracteristiques", "harmonisation", "modele"])
            site.to_csv(out / "controle_site_metriques.csv", index=False)
            site_summary.to_csv(out / "controle_site_resume.csv", index=False)
            figures.append(plot_site_controls(site_summary, out))

        if not args.sans_permutations and args.permutations:
            log(f"\n[3/4] Tests de permutation ({args.permutations} par type et par harmonisation)")
            pspecs = [s for s in specs if s["modele"] in args.permutation_modeles and s["harmonisation"] != "aucune"]
            if not pspecs:
                raise ValueError("Aucun modèle de permutation n'est sélectionné dans --modeles.")
            observed = reprise.charger(["permutation", "observe"])
            if observed is None:
                observed, _, _, _ = main_analysis(train_x, train_meta, args, pspecs, [])
                reprise.enregistrer(["permutation", "observe"], observed)
            perm = permutation_tests(train_x, train_meta, args, observed, pspecs, reprise)
            perm.to_csv(out / "permutations.csv", index=False)

        if not args.sans_lodo:
            log("\n[4/4] Leave-one-dataset-out (trouble contre témoin)")
            lspecs = [s for s in specs if s["harmonisation"] != "aucune"]
            lodo_df = lodo(train_x, train_meta, args, lspecs, reprise)
            lodo_summary = summarise(lodo_df, ["base_test", "harmonisation_base_test", "harmonisation", "modele"])
            lodo_df.to_csv(out / "lodo_metriques.csv", index=False)
            lodo_summary.to_csv(out / "lodo_resume.csv", index=False)
    except (OSError, ValueError) as exc:
        p.exit(1, f"Analyse arrêtée : {exc}\n")

    # ------------------------------------------------------------------ résumé console
    order = {h: i for i, h in enumerate(["aucune"] + args.harmonisations)}
    entete(f"RÉSULTATS 4 CLASSES (moyenne ± écart-type sur {args.repetitions} répétitions ; hasard = 0.25)")
    log("Même test pour tous les modèles et répétitions : choisir le meilleur sur ce test est optimiste.")
    s = summary.copy()
    s["_o"] = s["harmonisation"].map(order)
    s = s.sort_values(["_o"], kind="stable")
    for m in ["exactitude_equilibree", "f1_macro", "auc_ovr_macro"]:
        s[m + "_txt"] = s[m].map("{:.3f}".format) + " ± " + s[m + "_std"].map("{:.3f}".format)
    log(s[["harmonisation", "modele", "nombre_variables", "exactitude_equilibree_txt", "f1_macro_txt", "auc_ovr_macro_txt"]]
        .rename(columns={"exactitude_equilibree_txt": "exact_equilibree", "f1_macro_txt": "f1_macro",
                         "auc_ovr_macro_txt": "auc_ovr", "nombre_variables": "variables"})
        .to_string(index=False, float_format=lambda v: f"{v:.0f}"))
    log("\nRappel par classe et part des témoins de chaque base classés « témoin » :")
    log(fmt_table(s, ["harmonisation", "modele"] + [f"rappel_{c}" for c in CLASSES]
                  + [f"temoins_{b}_bien_classes" for b in BASES]))

    if site_summary is not None:
        log("\n" + "-" * 78 + "\nCONTRÔLES DE SITE : prédire la base d'origine (exactitude équilibrée ; hasard = 0.33)\n" + "-" * 78)
        piv = site_summary.pivot_table(index=["population", "caracteristiques", "modele"], columns="harmonisation",
                                       values="exactitude_equilibree", sort=False)
        log(piv[[c for c in ["aucune"] + args.harmonisations if c in piv.columns]].to_string(float_format=lambda v: f"{v:.3f}"))
        t = site_summary.query("population == 'temoins_seulement' and caracteristiques == 'entropies' "
                               "and modele != 'regression_logistique'")
        if len(t):
            log("\n→ (b) témoins seulement, entropies, meilleur modèle non linéaire, par harmonisation :")
            for h in args.harmonisations:
                sub = t[t["harmonisation"] == h]
                if not len(sub):
                    continue
                best = sub.loc[sub["exactitude_equilibree"].idxmax()]
                v = best["exactitude_equilibree"]
                verdict = ("effet de site NON neutralisé" if v > 0.45 else
                           "effet de site largement neutralisé" if v < 0.40 else "effet de site résiduel modéré")
                log(f"   {h:<15s} {best['modele']:<8s} {v:.3f} ± {best['exactitude_equilibree_std']:.3f} : {verdict}")

    if perm is not None:
        log("\n" + "-" * 78 + "\nTESTS DE PERMUTATION (exactitude équilibrée)\n" + "-" * 78)
        q = perm[perm["metrique"] == "exactitude_equilibree"].copy()
        q["_o"] = q["harmonisation"].map(order)
        log(fmt_table(q.sort_values(["permutation", "_o"], kind="stable"),
                      ["modele", "harmonisation", "permutation", "observe", "moyenne_nulle", "quantile_95_nul",
                       "gain_sur_nul", "p_valeur"]))
        log("  « intra_base » : patients/témoins mélangés dans chaque base ; le gain mesure l'apport lié au trouble.")

    if lodo_summary is not None:
        log("\n" + "-" * 78 + "\nLEAVE-ONE-DATASET-OUT : trouble contre témoin (exactitude équilibrée ; hasard = 0.50)\n" + "-" * 78)
        lp = lodo_summary.pivot_table(index=["base_test", "harmonisation_base_test", "modele"], columns="harmonisation",
                                      values="exactitude_equilibree", sort=False)
        log(lp[[c for c in args.harmonisations if c in lp.columns]].to_string(float_format=lambda v: f"{v:.3f}"))

    if Compteur.non_converges:
        log(f"\nAvertissement : {Compteur.non_converges} ajustements non convergés (voir max_iter).")
    ecrire_json(out / "controle_multiclasse.json", {
        "portee": "Évaluation exploratoire sur un test partagé ; choix du meilleur modèle sur ce test optimiste ; "
                  "ordre des électrodes schizophrénie/anxiété supposé.",
        "fusion": str(fdir), "dossiers_extraction": finfo.get("dossiers_extraction"),
        "canaux_communs": common,
        "effectifs": finfo.get("effectifs"),
        "harmonisations": {
            "zscore": "z-score par base sur les témoins d'entraînement du pli",
            "filtrage": f"z-score puis retrait de {args.filtrage_fraction:.0%} des variables prédisant la base "
                        f"(forêt d'arbres extrêmes, {args.filtrage_arbres} arbres)",
            "coral": f"z-score, ACP {args.coral_composantes} composantes sur les témoins, CORAL Ledoit-Wolf",
            "filtrage_coral": "filtrage puis CORAL"},
        "validation": f"Partition 80/20 groupée de 04, {args.repetitions} ajustements sur le même test ; "
                      "diagnostics et permutations sur train uniquement.",
        "figures": figures, "ajustements_non_converges": Compteur.non_converges,
        "duree_s": round(time.time() - start, 1), "arguments": arguments_dict(args),
        "versions": versions(("numpy", "pandas", "scikit-learn", "matplotlib", "xgboost"))})
    try:
        ecrire_manifeste(out, fdir, empreintes, arguments_dict(args), sauvegarde["modeles"])
    except (OSError, ValueError) as exc:
        p.exit(1, f"Provenance invalide : {exc}\n")
    log(f"\nDurée : {time.time() - start:.0f} s")
    log(f"SORTIE : {out}")


if __name__ == "__main__":
    main()
