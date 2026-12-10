import json
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("reseaux_etape07_test", ROOT / "07_reseaux_neurones.py")
cv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cv)

import numpy as np
import pandas as pd


def fixture(base=None):
    rows = []
    for base_index, name in enumerate(cv.BASES, 1):
        if base is not None and name != base:
            continue
        for label in (0, 1):
            for subject in range(12):
                sid = f"{name}_{label}_{subject:02d}"
                for window in range(2):
                    rows.append({
                        "subject_id": sid, "base": name, "label_binaire": label,
                        "classe": base_index if label else 0, "groupe": sid,
                        "partition": "train" if subject < 10 else "test", "window": window,
                    })
    meta = pd.DataFrame(rows)
    channels = ["F7"]
    columns = [f"F7|{band}|{measure}" for band in cv.BANDS for measure in cv.MEASURES]
    x = pd.DataFrame(np.tile(np.arange(len(meta))[:, None], (1, len(columns))), columns=columns)
    info = {"canaux_communs": channels, "canaux_par_base": {b: channels for b in cv.BASES},
            "agregation": "moyenne"}
    return x, None, meta, info, Path("fusion")


def args():
    return SimpleNamespace(
        modeles=["cnn1d"], plis=5, plis_internes=4, graine=7030, epoques=1, lr=0.003, decroissance=0.01,
        taille_lot=32, dropout=0.3, bruit=0.1, lissage=0.1, dim=16, tetes=4,
        couches_attention=1, tabm_k=8, tabm_largeur=64,
    )


class NeuralCVTests(unittest.TestCase):
    def test_notebook_configuration_and_syntax(self):
        notebook = json.loads((ROOT / "_pipeline_reseaux_neurones_cv.ipynb").read_text(encoding="utf-8"))
        cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
        for cell in cells:
            compile(cell, "notebook", "exec")
        namespace = {}
        exec(cells[0], namespace)
        self.assertEqual(namespace["plis"], 5)
        self.assertEqual(namespace["plis_internes"], 4)
        self.assertEqual(set(namespace["modeles"]), set(cv.DEEP))
        self.assertEqual(Path(namespace["commande"][2]).name, "07_reseaux_neurones.py")
        self.assertIn("--cv-train", namespace["commande"])

    def test_all_tasks_use_only_train_and_five_grouped_folds(self):
        calls = []

        def fake_train(name, shape, train_x, train_y, valid_x, n_classes, seed, options):
            calls.append((name, n_classes, len(train_y)))
            p = np.full((len(valid_x), n_classes), 1 / n_classes)
            return p, None

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(cv, "charger_fenetres", side_effect=lambda fusion, base, choix: fixture(base)), \
             patch.object(cv, "train_torch", side_effect=fake_train):
            output = {"path": Path(tmp), "metrics": [], "predictions": [], "reglages": []}
            for base in cv.BASES:
                x, meta, channels, _ = cv.charger_sujets_cv("fusion", base)
                self.assertEqual(len(meta), 20)
                cv.evaluer_tache_cv(f"binaire_{base}", x, meta, channels, args(), output)
            x, meta, channels, _ = cv.charger_sujets_cv("fusion")
            for task in ("binaire_combine", "multiclasse"):
                cv.evaluer_tache_cv(task, x, meta, channels, args(), output)
            self.assertEqual(len(calls), 5 * 5 * (4 * 4 + 1))
            metrics = pd.read_csv(Path(tmp) / "metriques_cv.csv")
            preds = pd.read_csv(Path(tmp) / "predictions_cv.csv")
            summary = pd.read_csv(Path(tmp) / "resume_cv.csv")
            self.assertEqual(len(summary), 5)
            self.assertEqual(len(json.loads((Path(tmp) / "reglages_cv.json").read_text(encoding="utf-8"))), 25)
            for task, group in metrics.groupby("tache"):
                self.assertEqual(set(group["pli"]), set(range(6)))
                task_preds = preds[preds["tache"].eq(task)]
                self.assertFalse(task_preds.duplicated("subject_id").any())
                self.assertTrue(task_preds["subject_id"].str[-2:].astype(int).lt(10).all())
                self.assertEqual(task_preds["groupe"].nunique(), len(task_preds))
                mean = group[group["pli"].ne(0)]["exactitude_equilibree"].mean()
                self.assertAlmostEqual(summary.loc[summary["tache"].eq(task), "exactitude_equilibree"].iloc[0], mean)

    def test_inner_search_selects_best_candidate_without_group_leakage(self):
        labels = np.tile([0, 1], 12)
        x = np.column_stack([np.arange(len(labels)), labels])
        groups = np.array([f"g{i}" for i in range(len(labels))])
        bases = np.repeat("depression", len(labels))
        calls = []

        def fake_train(name, shape, train_x, train_y, valid_x, n_classes, seed, options):
            self.assertTrue(set(train_x[:, 0]).isdisjoint(set(valid_x[:, 0])))
            calls.append((options.lr, options.dropout))
            prediction = valid_x[:, 1].astype(int) if (options.lr, options.dropout) == (0.003, 0.4) \
                else 1 - valid_x[:, 1].astype(int)
            return np.eye(2)[prediction], None

        with patch.object(cv, "train_torch", side_effect=fake_train):
            best, score, results = cv.regler_reseau_cv(
                "cnn1d", (1, 5, 5), x, labels, bases, groups, labels,
                [0, 1], "aucune", 42, args(),
            )
        self.assertEqual(best, {"lr": 0.003, "dropout": 0.4})
        self.assertEqual(score, 1.0)
        self.assertEqual(len(calls), 16)
        self.assertEqual([len(result["scores_plis"]) for result in results], [4] * 4)

    def test_outer_validation_is_excluded_from_all_inner_fits(self):
        calls = []

        def fake_train(name, shape, train_x, train_y, valid_x, n_classes, seed, options):
            calls.append((set(train_x[:, 0]), set(valid_x[:, 0])))
            return np.full((len(valid_x), n_classes), 1 / n_classes), None

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(cv, "charger_fenetres", side_effect=lambda fusion, base, choix: fixture(base)), \
             patch.object(cv, "train_torch", side_effect=fake_train):
            x, meta, channels, _ = cv.charger_sujets_cv("fusion", "depression")
            output = {"path": Path(tmp), "metrics": [], "predictions": [], "reglages": []}
            cv.evaluer_tache_cv("binaire_depression", x, meta, channels, args(), output)
            for fold in range(5):
                inner_calls = calls[fold * 17:fold * 17 + 16]
                outer_train, outer_valid = calls[fold * 17 + 16]
                self.assertTrue(outer_train.isdisjoint(outer_valid))
                for inner_train, inner_valid in inner_calls:
                    self.assertTrue(inner_train.isdisjoint(inner_valid))
                    self.assertEqual(inner_train | inner_valid, outer_train)
                    self.assertTrue((inner_train | inner_valid).isdisjoint(outer_valid))

    def test_all_architectures_train_and_predict_on_synthetic_data(self):
        rng = np.random.default_rng(42)
        shape = (2, 5, 5)
        x = rng.normal(size=(20, np.prod(shape)))
        y = np.tile([0, 1], 10)
        cv.torch.set_num_threads(1)
        for model in cv.DEEP:
            with self.subTest(model=model):
                proba, _ = cv.train_torch(model, shape, x, y, x[:4], 2, 42, args())
                self.assertEqual(proba.shape, (4, 2))
                self.assertTrue(np.isfinite(proba).all())
                np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)

    def test_main_saves_complete_run_with_real_training(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(cv, "nouveau_dossier", return_value=Path(tmp)), \
             patch.object(cv, "charger_fenetres", side_effect=lambda fusion, base, choix: fixture(base)), \
             patch.object(sys, "argv", ["07_reseaux_neurones.py", "--cv-train", "--fusion", tmp,
                                        "--modeles", "cnn1d", "--epoques", "1"]):
            out = cv.main()
            parameters = json.loads((out / "parametres.json").read_text(encoding="utf-8"))
            self.assertEqual(parameters["statut"], "termine")
            self.assertEqual(len(pd.read_csv(out / "resume_cv.csv")), 5)
            self.assertEqual(len(pd.read_csv(out / "metriques_cv.csv")), 30)


if __name__ == "__main__":
    unittest.main()
