import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

import controle_multisite as controle
from eeg_config import BASES


class ControleMultisiteTests(unittest.TestCase):
    def test_feature_sets_separate_entropy_power_and_lzc(self):
        cols = ["F3|A4|SampEn", "F3|large_bande|RCMPE_01",
                "F3|A4|LZC", "F3|A4|LogPower", "F3|A4|RelPower"]
        sets = controle.selectionner_caracteristiques(cols)
        self.assertEqual(sets["entropies"], cols[:2])
        self.assertEqual(sets["entropies_lzc"], cols[:3])
        self.assertEqual(sets["entropies_puissance"], cols[:2] + cols[3:])
        self.assertEqual(sets["toutes"], cols)
        self.assertEqual(sets["puissance_seule"], cols[3:])
        self.assertEqual(sets["lzc_seule"], cols[2:3])
        with self.assertRaisesRegex(ValueError, "requises"):
            controle.selectionner_caracteristiques(cols[:3])

    def test_end_to_end_excludes_diagnostic_test_and_patients(self):
        rows, values = [], []
        for b, base in enumerate(BASES):
            for subject in range(6):
                for window in range(2):
                    rows.append({
                        "subject_id": f"{base}_{subject}", "groupe": f"{base}_{subject}",
                        "base": base, "label_binaire": int(subject == 5),
                        "classe": int(subject == 5), "partition": "test" if subject == 4 else "train",
                    })
                    values.append([b + subject * 0.1, window, b + window, subject + 1])
        features = pd.DataFrame(values, columns=["F3|A4|SampEn", "F3|A4|LZC",
                                                 "F3|A4|LogPower", "F3|A4|RelPower"])
        meta = pd.DataFrame(rows)
        loader = (features, None, meta, {"canaux_communs": ["F3"]}, None)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fusion, out = root / "fusion", root / "resultats"
            fusion.mkdir()
            out.mkdir()
            for name in ("fusion.json", "partition_sujets.csv", "fenetres_communes.csv"):
                (fusion / name).write_text("test", encoding="utf-8")
            def fake_shap(model, x_valid, meta_valid, colonnes, pli, seed):
                participants = meta_valid.drop_duplicates("subject_id")
                variables = pd.DataFrame([
                    {"pli": pli, "subject_id": subject, "base_reelle": base,
                     "classe_sortie": cls, "n_fenetres": 2, "variable": col,
                     "famille": col.rsplit("|", 1)[-1], "shap_abs_moyen": 0.01}
                    for subject, base in zip(participants["subject_id"], participants["base"])
                    for cls in BASES for col in colonnes
                ])
                return variables, variables.drop(columns="variable")

            with patch.object(controle, "charger_fenetres", return_value=loader), \
                 patch.object(controle, "creer_modele", side_effect=lambda *args: DummyClassifier(strategy="prior")), \
                 patch.object(controle, "expliquer_shap_pli", side_effect=fake_shap) as shap_mock:
                summary = controle.executer(fusion, out, n_splits=2, seed=7)
            self.assertEqual(shap_mock.call_count, 4)
            self.assertEqual(len(summary), 24)
            self.assertTrue(np.allclose(summary["exactitude_equilibree"], 1 / 3))
            predictions = pd.read_csv(out / "predictions.csv")
            self.assertEqual(len(predictions), 24 * 12)
            self.assertFalse(predictions["subject_id"].str.endswith(("_4", "_5")).any())
            self.assertEqual(predictions.groupby(["jeu", "harmonisation", "modele"])["subject_id"].nunique().min(), 12)
            self.assertTrue(predictions.groupby(["jeu", "harmonisation", "modele", "groupe"])["pli"].nunique().eq(1).all())
            matrices = pd.read_csv(out / "matrices_confusion.csv")
            self.assertTrue(matrices.loc[matrices.pli.eq(0)].groupby(
                ["jeu", "harmonisation", "modele"])["n_sujets"].sum().eq(12).all())
            config = json.loads((out / "parametres.json").read_text(encoding="utf-8"))
            self.assertEqual(config["plis"], 2)
            self.assertIn("partition test exclue", config["population"])
            self.assertTrue((out / "comparaison_bases.png").is_file())
            families = pd.read_csv(out / "shap_familles_par_sujet.csv")
            self.assertEqual(set(families["harmonisation"]), {"aucune", "zscore"})
            self.assertFalse(families["subject_id"].str.endswith(("_4", "_5")).any())
            self.assertTrue((out / "shap_variables_resume.csv").is_file())
            self.assertTrue((out / "shap_familles.png").is_file())

    def test_tree_shap_explains_each_output_and_limits_windows(self):
        rng = np.random.default_rng(42)
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                              RandomForestClassifier(n_estimators=5, random_state=7))
        model.fit(rng.normal(size=(18, 3)), np.repeat(np.arange(3), 6))
        x_valid = rng.normal(size=(10, 3))
        meta = pd.DataFrame({"subject_id": ["a"] * 5 + ["b"] * 5,
                             "base": [BASES[0]] * 5 + [BASES[1]] * 5})
        cols = ["F3|large_bande|RCMPE_01", "F3|large_bande|RCMPE_02", "F3|A4|LZC"]
        variables, families = controle.expliquer_shap_pli(model, x_valid, meta, cols, 1, 7)
        self.assertEqual(len(variables), 2 * len(BASES) * len(cols))
        self.assertEqual(len(families), 2 * len(BASES) * 2)
        self.assertEqual(set(families["famille"]), {"RCMPE", "LZC"})
        self.assertTrue(families["n_fenetres"].eq(3).all())
        self.assertTrue(np.isfinite(variables["shap_abs_moyen"]).all())

    def test_rejects_non_training_controls(self):
        meta = pd.DataFrame({"partition": ["test"], "label_binaire": [0]})
        with self.assertRaisesRegex(ValueError, "partition train"):
            controle.evaluer_jeu(np.zeros((1, 1)), meta, [], "aucune", "foret_aleatoire", 1)


if __name__ == "__main__":
    unittest.main()
