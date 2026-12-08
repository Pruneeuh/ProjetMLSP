import json
import tempfile
import unittest
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "_pipeline_binaire_combine_notebook.ipynb"


def example_fusion():
    rows = []
    rng = np.random.default_rng(42)
    for base in ("depression", "schizophrenie", "anxiete"):
        for participant in range(20):
            for window in range(2):
                label = participant % 2
                rows.append({
                    "subject_id": f"{base}_{participant}",
                    "window": window,
                    "base": base,
                    "label_binaire": label,
                    "groupe": f"{base}_{participant}",
                    "partition": "train" if participant < 16 else "test",
                    "feature_a": label + rng.normal(0, 0.1),
                    "feature_b": rng.normal(),
                })
    data = pd.DataFrame(rows)
    return (data[["feature_a", "feature_b"]], None,
            data.drop(columns=["feature_a", "feature_b"]),
            {"canaux_communs": ["F7"]}, ROOT)


class CombinedBinaryNotebookTests(unittest.TestCase):
    def setUp(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.cells = ["".join(cell["source"]) for cell in notebook["cells"]
                      if cell["cell_type"] == "code"]
        self.assertEqual(len(self.cells), 5)

    def test_grouped_holdout_results_and_saved_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace = {}
            exec(compile(self.cells[0], str(NOTEBOOK), "exec"), namespace)
            namespace["repo"] = Path(directory)
            namespace["charger_fenetres"] = lambda *args, **kwargs: example_fusion()
            namespace["modeles"] = ["reference_majoritaire", "regression_logistique", "foret_aleatoire"]
            namespace["graine"] = 0
            namespace["shap_fond"] = 3
            namespace["shap_sujets"] = 4
            namespace["tune_and_fit"] = partial(namespace["tune_and_fit"], draws=1)
            exec(compile(self.cells[1], str(NOTEBOOK), "exec"), namespace)
            exec(compile(self.cells[2], str(NOTEBOOK), "exec"), namespace)

            out = namespace["out"]
            metrics = pd.read_csv(out / "metriques_test.csv")
            per_base = pd.read_csv(out / "metriques_par_base.csv")
            predictions = pd.read_csv(out / "predictions_test.csv")
            self.assertEqual(set(metrics["modele"]), set(namespace["modeles"]))
            self.assertTrue(metrics["n_sujets"].eq(12).all())
            self.assertEqual(len(per_base), 9)
            self.assertEqual(len(predictions), 36)
            self.assertTrue(predictions["subject_id"].str.extract(r"_(\d+)$")[0].astype(int).ge(16).all())
            np.testing.assert_allclose(predictions["proba_temoin"] + predictions["proba_trouble"], 1)
            self.assertEqual(json.loads((out / "parametres.json").read_text(encoding="utf-8"))
                             ["classes"], {"0": "temoin", "1": "trouble"})
            self.assertTrue((out / "reglages.json").is_file())
            exec(compile(self.cells[3], str(NOTEBOOK), "exec"), namespace)
            shap_values = pd.read_csv(out / "shap_valeurs.csv")
            self.assertEqual(set(shap_values["modele"]), {"regression_logistique", "foret_aleatoire"})
            self.assertEqual(set(shap_values["variable"]), {"feature_a", "feature_b"})
            self.assertEqual(set(shap_values["tache"]), {"binaire_combine"})
            self.assertEqual(set(shap_values[shap_values["modele"].eq("foret_aleatoire")]["classe"]),
                             {"temoin", "trouble"})
            self.assertEqual(set(shap_values[shap_values["modele"].eq("regression_logistique")]["classe"]),
                             {"trouble"})
            self.assertTrue(np.isfinite(shap_values["shap_abs_moyen"]).all())
            self.assertTrue((shap_values["shap_abs_moyen"] >= 0).all())
            for name in namespace["modeles_shap"]:
                self.assertTrue((out / f"shap_{name}.png").is_file())
            metadata = json.loads((out / "interpretabilite.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["partition_expliquee"], "test")
            self.assertEqual(metadata["shap_sujets_max"], 4)
            exec(compile(self.cells[4], str(NOTEBOOK), "exec"), namespace)

    def test_missing_dataset_is_rejected(self):
        namespace = {}
        exec(compile(self.cells[0], str(NOTEBOOK), "exec"), namespace)
        ent, amp, meta, info, folder = example_fusion()
        keep = meta["base"].ne("anxiete")
        namespace["charger_fenetres"] = lambda *args, **kwargs: (
            ent.loc[keep], amp, meta.loc[keep], info, folder)
        with self.assertRaisesRegex(ValueError, "trois bases"):
            exec(compile(self.cells[1], str(NOTEBOOK), "exec"), namespace)


if __name__ == "__main__":
    unittest.main()
