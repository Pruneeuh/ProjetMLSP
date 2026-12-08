import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import eeg_tuning
import eeg_utils
import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "_pipeline_binaire_combine_notebook.ipynb"
SPEC = importlib.util.spec_from_file_location("classification_multiclasse_test", ROOT / "06_classification_multiclasse.py")
multiclass = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(multiclass)


def example_fusion(folder):
    rows = []
    rng = np.random.default_rng(42)
    for base_index, base in enumerate(("depression", "schizophrenie", "anxiete"), 1):
        for participant in range(20):
            for window in range(2):
                label = participant % 2
                rows.append({
                    "subject_id": f"{base}_{participant}",
                    "window": window,
                    "base": base,
                    "label_binaire": label,
                    "classe": base_index if label else 0,
                    "groupe": f"{base}_{participant}",
                    "partition": "train" if participant < 16 else "test",
                    "feature_a": label + rng.normal(0, 0.1),
                    "feature_b": rng.normal(),
                })
    data = pd.DataFrame(rows)
    return (data[["feature_a", "feature_b"]], None,
            data.drop(columns=["feature_a", "feature_b"]), {"canaux_communs": ["F7"]}, folder)


class CombinedBinaryNotebookTests(unittest.TestCase):
    def test_notebook_launches_binary_mode(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(cells), 3)
        for cell in cells:
            compile(cell, str(NOTEBOOK), "exec")
        namespace = {}
        exec(compile(cells[0], str(NOTEBOOK), "exec"), namespace)
        command = namespace["commande"]
        self.assertEqual(command[command.index("--tache") + 1], "binaire-combine")
        self.assertEqual(command[command.index("--plis") + 1], "5")
        self.assertEqual(command[command.index("--plis-internes") + 1], "4")
        self.assertIn("--shap", command)
        self.assertEqual(set(namespace["modeles"]), {
            "regression_logistique", "mlp", "svm", "svm_rbf", "knn",
            "foret_aleatoire", "lda", "xgboost", "lightgbm",
        })

    def test_binary_mode_nested_cv_holdout_shap_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fusion = root / "fusion"
            fusion.mkdir()
            for name in ("fusion.json", "partition_sujets.csv", "fenetres_communes.csv"):
                (fusion / name).write_text("fixture", encoding="utf-8")
            data = example_fusion(fusion)
            calls = []
            original_tune = multiclass.tune_and_fit

            def record_tune(name, x, y, groups, strata, *args, **kwargs):
                calls.append((name, set(groups), kwargs["inner_folds"], set(y)))
                if name != "reference_majoritaire":
                    folds = eeg_tuning.plis_groupes(strata, groups, kwargs["inner_folds"], 0)
                    self.assertEqual(len(folds), 4)
                    for tr, va in folds:
                        self.assertTrue(set(groups[tr]).isdisjoint(groups[va]))
                return original_tune(name, x, y, groups, strata, *args, **kwargs)

            argv = ["06_classification_multiclasse.py", "--tache", "binaire-combine",
                    "--fusion", str(fusion), "--modeles", "regression_logistique", "foret_aleatoire",
                    "--plis", "5", "--plis-internes", "4", "--tirages-tuning", "1",
                    "--graine", "0", "--cpu", "--shap", "--shap-fond", "3", "--shap-sujets", "4",
                    "--reprendre", "--cv-seulement"]
            with patch.object(eeg_utils, "SORTIES", root / "sorties"), \
                 patch.object(multiclass, "charger_fenetres", return_value=data), \
                 patch.object(multiclass, "tune_and_fit", side_effect=record_tune), \
                 patch.object(sys, "argv", argv):
                multiclass.main()
                folders = sorted((root / "sorties" / "binaire_combine").iterdir())
                cv_out = folders[-1]
                self.assertEqual(len(calls), 15)
                self.assertFalse((cv_out / "predictions_test.csv").exists())
                self.assertFalse((cv_out / "shap_valeurs.csv").exists())
                argv.remove("--cv-seulement")
                multiclass.main()
                out = sorted((root / "sorties" / "binaire_combine").iterdir())[-1]
                self.assertEqual(len(calls), 18)
                self.assertTrue(all(call[2:] == (4, {0, 1}) for call in calls))
                cv_metrics = pd.read_csv(out / "metriques_cv.csv")
                cv_preds = pd.read_csv(out / "predictions_cv.csv")
                expected_models = {"reference_majoritaire", "regression_logistique", "foret_aleatoire"}
                self.assertEqual(set(cv_metrics["modele"]), expected_models)
                self.assertEqual(len(cv_metrics), 18)
                self.assertEqual(set(cv_metrics["pli"]), set(range(6)))
                self.assertTrue(cv_metrics.loc[cv_metrics["pli"].eq(0), "n_sujets"].eq(48).all())
                self.assertEqual(len(cv_preds), 144)
                self.assertFalse(cv_preds.duplicated(["modele", "subject_id"]).any())
                self.assertTrue(cv_preds["subject_id"].str.extract(r"_(\d+)$")[0].astype(int).lt(16).all())
                for name in expected_models:
                    model_calls = [call for call in calls[:15] if call[0] == name]
                    self.assertEqual(len(model_calls), 5)
                    for fold, (_, training_groups, _, _) in enumerate(model_calls, 1):
                        val_groups = set(cv_preds.loc[cv_preds["modele"].eq(name) & cv_preds["pli"].eq(fold), "groupe"])
                        self.assertTrue(training_groups.isdisjoint(val_groups))
                self.assertEqual(len(json.loads((out / "reglages_cv.json").read_text(encoding="utf-8"))), 15)
                self.assertTrue((out / "resume_cv.csv").is_file())
                test_preds = pd.read_csv(out / "predictions_test.csv")
                self.assertEqual(len(test_preds), 36)
                self.assertTrue(test_preds["subject_id"].str.extract(r"_(\d+)$")[0].astype(int).ge(16).all())
                np.testing.assert_allclose(test_preds["proba_temoin"] + test_preds["proba_trouble"], 1)
                self.assertEqual(len(pd.read_csv(out / "metriques_par_base.csv")), 9)
                manifest = json.loads((out / "modeles.json").read_text(encoding="utf-8"))
                for record in manifest["modeles"]:
                    self.assertEqual(set(joblib.load(out / record["fichier"]).classes_), {0, 1})
                shap_values = pd.read_csv(out / "shap_valeurs.csv")
                self.assertEqual(set(shap_values["modele"]), {"regression_logistique", "foret_aleatoire"})
                self.assertTrue(np.isfinite(shap_values["shap_abs_moyen"]).all())
                for name in ("regression_logistique", "foret_aleatoire"):
                    self.assertTrue((out / f"shap_{name}.png").is_file())
                self.assertEqual(json.loads((out / "interpretabilite.json").read_text(encoding="utf-8"))
                                 ["partition_expliquee"], "test")

                multiclass.main()
                resumed = sorted((root / "sorties" / "binaire_combine").iterdir())[-1]
                self.assertEqual(len(calls), 18)
                self.assertEqual(json.loads((resumed / "reglages_cv.json").read_text(encoding="utf-8")),
                                 json.loads((out / "reglages_cv.json").read_text(encoding="utf-8")))
                pd.testing.assert_frame_equal(pd.read_csv(resumed / "predictions_cv.csv"), cv_preds)
                pd.testing.assert_frame_equal(pd.read_csv(resumed / "predictions_test.csv"), test_preds)
                self.assertTrue((resumed / "shap_valeurs.csv").is_file())


if __name__ == "__main__":
    unittest.main()
