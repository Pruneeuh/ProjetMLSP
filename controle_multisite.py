"""Predict source dataset among training controls using grouped window-based CV."""

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import eeg_harmonisation as eh
from eeg_config import BASES, GRAINE, PUISSANCES
from eeg_fenetres import charger_fenetres, moyenner_sujets


ROOT = Path(__file__).resolve().parent
FEATURE_SETS = {
    "entropies": (False, False, True),
    "entropies_lzc": (False, True, True),
    "entropies_puissance": (True, False, True),
    "toutes": (True, True, True),
    "puissance_seule": (True, False, False),
    "lzc_seule": (False, True, False),
}
SHAP_WINDOWS_PER_SUBJECT = 3


def selectionner_caracteristiques(columns):
    """Partition features by their exact measure name."""
    names = pd.Index(columns)
    if names.has_duplicates:
        raise ValueError("Noms de caractéristiques dupliqués.")
    measures = names.str.rsplit("|", n=1).str[-1]
    power = measures.isin(PUISSANCES)
    lzc = measures == "LZC"
    entropy = ~(power | lzc)
    if not power.any() or not lzc.any() or not entropy.any():
        raise ValueError("Les variables de puissance, LZC et d'entropie sont toutes requises.")
    return {
        name: names[(power if use_power else False) | (lzc if use_lzc else False)
                    | (entropy if use_entropy else False)].tolist()
        for name, (use_power, use_lzc, use_entropy) in FEATURE_SETS.items()
    }


def creer_modele(nom, seed):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if nom == "regression_logistique":
        return make_pipeline(imputer, StandardScaler(),
                             LogisticRegression(class_weight="balanced", max_iter=5000, random_state=seed))
    if nom == "foret_aleatoire":
        return make_pipeline(imputer, RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=1))
    raise ValueError(f"Modèle inconnu : {nom}")


def expliquer_shap_pli(model, x_valid, meta_valid, colonnes, pli, seed):
    """Explain held-out windows with the forest fitted on the corresponding training fold."""
    import shap

    subjects = meta_valid["subject_id"].to_numpy()
    rng = np.random.default_rng(seed)
    selected = []
    for subject in np.unique(subjects):
        indexes = np.flatnonzero(subjects == subject)
        selected.extend(rng.choice(indexes, size=min(SHAP_WINDOWS_PER_SUBJECT, len(indexes)),
                                   replace=False))
    selected = np.asarray(selected, dtype=int)
    selected_meta = meta_valid.iloc[selected].reset_index(drop=True)
    transformed = model[:-1].transform(x_valid[selected])
    forest = model[-1]
    explainer = shap.TreeExplainer(forest, feature_perturbation="tree_path_dependent")
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    values = np.asarray(values)
    expected_shape = (len(selected), len(colonnes), len(BASES))
    if values.shape != expected_shape or not np.isfinite(values).all():
        raise ValueError(f"Forme ou valeurs SHAP invalides : {values.shape}, attendu {expected_shape}.")
    base_values = np.asarray(explainer.expected_value).reshape(-1)
    if base_values.shape != (len(BASES),):
        raise ValueError(f"Valeurs de référence SHAP inattendues : {base_values.shape}.")
    proba = forest.predict_proba(transformed)
    if not np.allclose(values.sum(axis=1) + base_values, proba, rtol=1e-5, atol=1e-6):
        raise ValueError("Les contributions SHAP ne reproduisent pas les probabilités de la forêt.")

    measures = np.array([column.rsplit("|", 1)[-1] for column in colonnes])
    families = np.array([name.split("_", 1)[0] if name.startswith(("RCMSE_", "RCMPE_")) else name
                         for name in measures])
    variable_rows, family_rows = [], []
    for subject in np.unique(selected_meta["subject_id"]):
        rows = np.flatnonzero(selected_meta["subject_id"].to_numpy() == subject)
        actual_base = selected_meta.iloc[rows[0]]["base"]
        for k, output_base in enumerate(BASES):
            common = {"pli": pli, "subject_id": subject, "base_reelle": actual_base,
                      "classe_sortie": output_base, "n_fenetres": len(rows)}
            variable_rows.append(pd.DataFrame({
                **common, "variable": colonnes, "famille": families,
                "shap_abs_moyen": np.abs(values[rows, :, k]).mean(axis=0),
            }))
            for family in np.unique(families):
                contribution = values[rows, :, k][:, families == family].sum(axis=1)
                family_rows.append({**common, "famille": family,
                                    "shap_abs_moyen": float(np.abs(contribution).mean())})
    return pd.concat(variable_rows, ignore_index=True), pd.DataFrame(family_rows)


def evaluer_jeu(x, meta, folds, harmonisation, modele, seed, shap_columns=None):
    """Predict all training controls out of fold, then average windows per participant."""
    meta = meta.reset_index(drop=True)
    if not meta["partition"].eq("train").all() or not meta["label_binaire"].eq(0).all():
        raise ValueError("Seuls les témoins de la partition train peuvent être analysés.")
    if not np.isfinite(x[~np.isnan(x)]).all():
        raise ValueError("Les caractéristiques contiennent des valeurs infinies.")
    bases = meta["base"].to_numpy()
    y = pd.Categorical(bases, categories=BASES).codes
    if set(y) != set(range(len(BASES))):
        raise ValueError(f"Les témoins des trois bases sont requis : {BASES}.")
    proba = np.full((len(meta), len(BASES)), np.nan)
    fold_ids = np.zeros(len(meta), dtype=int)
    shap_variables, shap_families = [], []
    for fold, (tr, va) in enumerate(folds, 1):
        if set(meta.iloc[tr]["groupe"]) & set(meta.iloc[va]["groupe"]):
            raise ValueError(f"Groupes communs dans le pli {fold}.")
        if (fold_ids[va] != 0).any() or set(y[tr]) != set(range(len(BASES))) or set(y[va]) != set(range(len(BASES))):
            raise ValueError(f"Partition ou classes invalides dans le pli {fold}.")
        x_tr, x_va = eh.harmonise(
            x[tr], x[va], bases[tr], bases[va], np.ones(len(tr), dtype=bool), harmonisation)
        fitted = creer_modele(modele, seed + fold - 1)
        fitted.fit(x_tr, y[tr])
        if not np.array_equal(fitted.classes_, np.arange(len(BASES))):
            raise ValueError(f"Classes du modèle invalides dans le pli {fold}.")
        proba[va] = fitted.predict_proba(x_va)
        fold_ids[va] = fold
        if shap_columns is not None:
            variables, families = expliquer_shap_pli(
                fitted, x_va, meta.iloc[va], shap_columns, fold, seed + fold - 1)
            shap_variables.append(variables)
            shap_families.append(families)
    if not (fold_ids > 0).all() or not np.isfinite(proba).all():
        raise ValueError("Certaines fenêtres n'ont pas de prédiction hors pli valide.")
    participants, subject_proba = moyenner_sujets(meta, y, proba)
    subject_folds = pd.Series(fold_ids, index=meta["subject_id"]).groupby(level=0)
    if not subject_folds.nunique().eq(1).all():
        raise ValueError("Un participant apparaît dans plusieurs plis.")
    predictions = participants.reset_index()[["subject_id", "groupe", "base", "classe"]]
    predictions["pli"] = subject_folds.first().reindex(participants.index).to_numpy()
    predictions["prediction"] = [BASES[i] for i in np.argmax(subject_proba, axis=1)]
    for i, base in enumerate(BASES):
        predictions[f"proba_{base}"] = subject_proba[:, i]

    metrics, matrices = [], []
    for fold in [0, *range(1, len(folds) + 1)]:
        subset = predictions if fold == 0 else predictions.loc[predictions["pli"].eq(fold)]
        if set(subset["base"]) != set(BASES):
            raise ValueError(f"Classe absente du pli {fold}.")
        recalls = recall_score(subset["base"], subset["prediction"], labels=BASES, average=None)
        metrics.append({"pli": fold, "n_sujets": len(subset),
                        "exactitude_equilibree": balanced_accuracy_score(subset["base"], subset["prediction"]),
                        **{f"rappel_{base}": recalls[i] for i, base in enumerate(BASES)}})
        matrix = confusion_matrix(subset["base"], subset["prediction"], labels=BASES)
        for i, actual in enumerate(BASES):
            for j, predicted in enumerate(BASES):
                matrices.append({"pli": fold, "base_reelle": actual, "base_predite": predicted,
                                 "n_sujets": int(matrix[i, j])})
    return (pd.DataFrame(metrics), predictions, pd.DataFrame(matrices),
            pd.concat(shap_variables, ignore_index=True) if shap_variables else None,
            pd.concat(shap_families, ignore_index=True) if shap_families else None)


def empreinte(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def executer(fusion, out, n_splits=5, seed=GRAINE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    import sklearn

    features, _, all_meta, info, _ = charger_fenetres(fusion, choix="etendues_puissances")
    mask = all_meta["partition"].eq("train") & all_meta["label_binaire"].eq(0)
    meta = all_meta.loc[mask].reset_index(drop=True)
    features = features.loc[mask].reset_index(drop=True)
    if meta.empty:
        raise ValueError("Aucun témoin d'entraînement dans la fusion.")
    if not meta["classe"].eq(0).all():
        raise ValueError("Étiquettes témoin incohérentes.")
    groups = meta.groupby("groupe")["base"].first()
    if set(groups.unique()) != set(BASES) or groups.value_counts().min() < n_splits:
        raise ValueError(f"Au moins {n_splits} groupes de témoins par base sont requis.")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    group_ids = groups.index.to_numpy()
    folds = [(np.flatnonzero(meta["groupe"].isin(group_ids[tr])),
              np.flatnonzero(meta["groupe"].isin(group_ids[va])))
             for tr, va in splitter.split(group_ids, groups.to_numpy())]
    sets = selectionner_caracteristiques(features.columns)
    pd.DataFrame([{"jeu": name, "variable": col} for name, cols in sets.items() for col in cols]).to_csv(
        out / "variables.csv", index=False)
    counts = meta.groupby("base").agg(fenetres=("subject_id", "size"), sujets=("subject_id", "nunique"),
                                      groupes=("groupe", "nunique")).reindex(BASES)
    counts.to_csv(out / "effectifs_temoins_train.csv")
    settings = {
        "fusion": str(Path(fusion).resolve()),
        "empreintes_sha256": {name: empreinte(Path(fusion) / name) for name in
                              ("fusion.json", "partition_sujets.csv", "fenetres_communes.csv")},
        "empreintes_code_sha256": {name: empreinte(ROOT / name) for name in
                                   ("controle_multisite.py", "eeg_fenetres.py",
                                    "eeg_harmonisation.py", "eeg_config.py", "eeg_utils.py")},
        "population": "Témoins de la partition train seulement ; partition test exclue.",
        "canaux_communs": info["canaux_communs"],
        "bases": BASES, "plis": n_splits, "graine": seed,
        "modeles": ["regression_logistique", "foret_aleatoire"],
        "harmonisations": ["aucune", "zscore"],
        "jeux": {name: len(cols) for name, cols in sets.items()},
        "chance_exactitude_equilibree": 1 / len(BASES),
        "unite_evaluation": "Participant ; moyenne des probabilités des fenêtres hors pli.",
        "zscore": "Ajusté par base sur les seuls témoins d'entraînement du pli ; nécessite la base connue.",
        "interpretation": "Prédiction exploratoire de base ; ne démontre ni causalité, ni fuite train/test.",
        "shap": {
            "modele": "foret_aleatoire",
            "jeu": "toutes",
            "harmonisations": ["aucune", "zscore"],
            "fenetres_max_par_sujet": SHAP_WINDOWS_PER_SUBJECT,
            "methode": "TreeSHAP tree_path_dependent ; forêts de chaque pli ; probabilité par base.",
            "agregation_variables": "Moyenne des valeurs absolues par fenêtre, puis par participant.",
            "agregation_familles": "Somme des contributions signées par famille et fenêtre, puis valeur absolue ; moyenne par participant.",
            "moyenne_3_classes": "Moyenne égale des sorties des trois bases, après moyenne sur les participants.",
            "limites": "Regroupement a posteriori des SHAP individuels, pas SHAP de coalitions de familles ; non causal.",
        },
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "shap": shap.__version__},
    }
    (out / "parametres.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
    all_metrics, all_predictions, all_matrices = [], [], []
    all_shap_variables, all_shap_families = [], []
    for name, cols in sets.items():
        x = features[cols].to_numpy(dtype=float)
        for method in settings["harmonisations"]:
            for model in settings["modeles"]:
                logging.info("Jeu=%s (%s variables), harmonisation=%s, modèle=%s", name, len(cols), method, model)
                shap_columns = cols if name == "toutes" and model == "foret_aleatoire" else None
                metrics, predictions, matrices, shap_variables, shap_families = evaluer_jeu(
                    x, meta, folds, method, model, seed, shap_columns=shap_columns)
                for frame in (metrics, predictions, matrices):
                    frame["jeu"], frame["harmonisation"], frame["modele"] = name, method, model
                all_metrics.append(metrics)
                all_predictions.append(predictions)
                all_matrices.append(matrices)
                logging.info("Exactitude équilibrée hors pli regroupée : %.3f",
                             metrics.loc[metrics["pli"].eq(0), "exactitude_equilibree"].iloc[0])
                pd.concat(all_metrics, ignore_index=True).to_csv(out / "metriques.csv", index=False)
                pd.concat(all_predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False)
                pd.concat(all_matrices, ignore_index=True).to_csv(out / "matrices_confusion.csv", index=False)
                if shap_variables is not None:
                    shap_variables["harmonisation"] = method
                    shap_families["harmonisation"] = method
                    all_shap_variables.append(shap_variables)
                    all_shap_families.append(shap_families)
                    pd.concat(all_shap_variables, ignore_index=True).to_csv(
                        out / "shap_variables_par_sujet.csv", index=False)
                    pd.concat(all_shap_families, ignore_index=True).to_csv(
                        out / "shap_familles_par_sujet.csv", index=False)
    metrics = pd.concat(all_metrics, ignore_index=True)
    pooled = metrics.loc[metrics["pli"].eq(0)].drop(columns="pli")
    fold_summary = (metrics.loc[metrics["pli"].ne(0)]
                    .groupby(["jeu", "harmonisation", "modele"])["exactitude_equilibree"]
                    .agg(moyenne_plis="mean", ecart_type_plis="std").reset_index())
    summary = pooled.merge(fold_summary, on=["jeu", "harmonisation", "modele"], validate="one_to_one")
    summary.to_csv(out / "resume.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, method in zip(axes, settings["harmonisations"]):
        table = summary.loc[summary["harmonisation"].eq(method)].pivot(
            index="jeu", columns="modele", values="exactitude_equilibree").reindex(list(FEATURE_SETS))
        table.plot.bar(ax=ax, rot=35)
        ax.axhline(1 / len(BASES), color="black", linestyle="--", label="hasard équilibré")
        ax.set_title(f"Harmonisation : {method}")
        ax.set_xlabel("")
        ax.set_ylabel("Exactitude équilibrée hors pli regroupée")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
    fig.suptitle("Prédiction de la base parmi les témoins train")
    fig.tight_layout()
    fig.savefig(out / "comparaison_bases.png", dpi=180)
    plt.close(fig)
    if len(all_shap_variables) != len(settings["harmonisations"]):
        raise ValueError("Les résultats SHAP des deux harmonisations sont requis.")
    shap_summaries = {}
    for kind, frames, keys in (
        ("variables", all_shap_variables, ["variable", "famille"]),
        ("familles", all_shap_families, ["famille"]),
    ):
        data = pd.concat(frames, ignore_index=True)
        by_class = data.groupby(["harmonisation", "classe_sortie", *keys], as_index=False).agg(
            shap_abs_moyen=("shap_abs_moyen", "mean"), n_sujets=("subject_id", "nunique"))
        global_mean = by_class.groupby(["harmonisation", *keys], as_index=False).agg(
            shap_abs_moyen=("shap_abs_moyen", "mean"), n_sujets=("n_sujets", "min"))
        global_mean["classe_sortie"] = "moyenne_3_classes"
        result = pd.concat([by_class, global_mean], ignore_index=True)
        result.to_csv(out / f"shap_{kind}_resume.csv", index=False)
        shap_summaries[kind] = result
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True)
    for ax, method in zip(axes, settings["harmonisations"]):
        data = shap_summaries["familles"]
        rows = data.loc[data["harmonisation"].eq(method) & data["classe_sortie"].eq("moyenne_3_classes")]
        rows = rows.sort_values("shap_abs_moyen")
        ax.barh(rows["famille"], rows["shap_abs_moyen"])
        ax.set_title(f"Harmonisation : {method}")
        ax.set_xlabel("Moyenne de |somme SHAP| (probabilité)")
    fig.suptitle("Forêt aléatoire : importance des familles pour prédire la base")
    fig.tight_layout()
    fig.savefig(out / "shap_familles.png", dpi=180)
    plt.close(fig)
    logging.info("Terminé. Résumé : %s", out / "resume.csv")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion", type=Path, required=True)
    parser.add_argument("--plis", type=int, default=5)
    parser.add_argument("--graine", type=int, default=GRAINE)
    args = parser.parse_args()
    if args.plis < 2:
        parser.error("--plis doit être au moins 2.")
    parent = ROOT / "sorties" / "controle_multisite_temoins"
    parent.mkdir(parents=True, exist_ok=True)
    out = parent / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(out / "execution.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    logging.info("Sortie : %s", out)
    try:
        executer(args.fusion, out, args.plis, args.graine)
    except Exception:
        logging.exception("Le contrôle multisite a échoué.")
        raise
    print(f"SORTIE : {out}", flush=True)


if __name__ == "__main__":
    main()
