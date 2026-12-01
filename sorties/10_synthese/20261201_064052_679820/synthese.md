# Synthèse des résultats

Moyenne ± écart-type sur les répétitions ; IC 95 % bootstrap par sujet (probabilités moyennées sur les répétitions). Les métriques par classe et leurs IC de rappel sont dans metriques_par_classe.csv. Les IC conditionnent sur les prédictions disponibles et ne comprennent pas toute l'incertitude d'entraînement ou de sélection du modèle.

La base et le trouble sont confondus en multiclasse : l'harmonisation ne démontre pas une généralisation clinique. Les étiquettes d'anxiété proviennent du dépistage GAD-7. Les explications SHAP décrivent le modèle et ne démontrent pas de causalité.

Les résultats test 80/20 portent sur les mêmes sujets test pour toutes les répétitions ; la sélection du meilleur modèle sur ce test rend sa performance optimiste.
SHAP de 09 : vérifier interpretabilite.json pour la provenance et la portée ; les anciennes sorties peuvent concerner d'autres modèles (source : /home/ulaval.ca/kebel33/work/ProjetMLSP/sorties/09_interpretabilite/20261201_061814_188363).

| Tâche | Harmonisation | Modèle | n | Exact. équilibrée (%) | IC 95 % (%) | AUC [IC 95 %] | Brier |
|---|---|---|---|---|---|---|---|
| binaire_anxiete | aucune | regression_logistique | 8 | 86.7 ± 5.8 | [66.7 ; 100.0] | 0.867 [0.50 ; 1.00] | 0.364 |
| binaire_anxiete | aucune | svm | 8 | 86.7 ± 5.8 | [66.7 ; 100.0] | 0.822 [0.50 ; 1.00] | 0.347 |
| binaire_anxiete | aucune | lda | 8 | 86.7 ± 5.8 | [66.7 ; 100.0] | 0.867 [0.50 ; 1.00] | 0.365 |
| binaire_anxiete | aucune | mlp | 8 | 83.3 ± 5.8 | [66.7 ; 100.0] | 0.911 [0.62 ; 1.00] | 0.292 |
| binaire_anxiete | aucune | reference_amplitude | 8 | 66.7 ± 11.5 | [50.0 ; 80.0] | 0.778 [0.25 ; 1.00] | 0.506 |
| binaire_anxiete | aucune | knn | 8 | 64.4 ± 8.4 | [28.6 ; 93.0] | 0.600 [0.25 ; 1.00] | 0.504 |
| binaire_anxiete | aucune | lightgbm | 8 | 52.2 ± 5.1 | [14.3 ; 87.5] | 0.533 [0.13 ; 1.00] | 0.554 |
| binaire_anxiete | aucune | xgboost | 8 | 50.0 ± 5.8 | [14.3 ; 87.5] | 0.622 [0.14 ; 1.00] | 0.487 |
| binaire_anxiete | aucune | reference_majoritaire | 8 | 50.0 ± 0.0 | [50.0 ; 50.0] | 0.500 [0.50 ; 0.50] | 0.470 |
| binaire_anxiete | aucune | foret_aleatoire | 8 | 44.4 ± 3.8 | [28.6 ; 93.0] | 0.556 [0.17 ; 1.00] | 0.489 |
| binaire_depression | aucune | svm | 11 | 93.9 ± 5.4 | [100.0 ; 100.0] | 0.978 [1.00 ; 1.00] | 0.142 |
| binaire_depression | aucune | knn | 11 | 91.7 ± 0.0 | [75.0 ; 100.0] | 1.000 [1.00 ; 1.00] | 0.113 |
| binaire_depression | aucune | foret_aleatoire | 11 | 90.0 ± 0.0 | [66.7 ; 100.0] | 0.967 [0.83 ; 1.00] | 0.195 |
| binaire_depression | aucune | lda | 11 | 90.0 ± 0.0 | [66.7 ; 100.0] | 1.000 [1.00 ; 1.00] | 0.088 |
| binaire_depression | aucune | mlp | 11 | 87.2 ± 4.8 | [66.7 ; 100.0] | 0.967 [0.83 ; 1.00] | 0.144 |
| binaire_depression | aucune | reference_amplitude | 11 | 83.3 ± 5.8 | [50.0 ; 100.0] | 0.989 [1.00 ; 1.00] | 0.203 |
| binaire_depression | aucune | regression_logistique | 11 | 80.0 ± 0.0 | [50.0 ; 100.0] | 0.956 [0.80 ; 1.00] | 0.230 |
| binaire_depression | aucune | lightgbm | 11 | 80.0 ± 0.0 | [50.0 ; 100.0] | 0.944 [0.83 ; 1.00] | 0.224 |
| binaire_depression | aucune | xgboost | 11 | 77.2 ± 4.8 | [50.0 ; 100.0] | 0.944 [0.71 ; 1.00] | 0.229 |
| binaire_depression | aucune | reference_majoritaire | 11 | 50.0 ± 0.0 | [50.0 ; 50.0] | 0.433 [0.19 ; 0.73] | 0.500 |
| binaire_depression | aucune | reference_canaux_origine | 11 | 100.0 ± 0.0 | [100.0 ; 100.0] | 1.000 [1.00 ; 1.00] | 0.047 |
| binaire_schizophrenie | aucune | lda | 17 | 81.9 ± 0.0 | [61.4 ; 100.0] | 0.856 [0.60 ; 1.00] | 0.324 |
| binaire_schizophrenie | aucune | regression_logistique | 17 | 79.9 ± 3.6 | [61.4 ; 100.0] | 0.819 [0.54 ; 1.00] | 0.336 |
| binaire_schizophrenie | aucune | mlp | 17 | 77.8 ± 3.6 | [53.8 ; 93.8] | 0.875 [0.65 ; 1.00] | 0.372 |
| binaire_schizophrenie | aucune | svm | 17 | 77.8 ± 3.6 | [53.8 ; 93.8] | 0.875 [0.69 ; 1.00] | 0.338 |
| binaire_schizophrenie | aucune | xgboost | 17 | 75.7 ± 0.0 | [53.8 ; 93.8] | 0.903 [0.73 ; 1.00] | 0.315 |
| binaire_schizophrenie | aucune | reference_amplitude | 17 | 74.8 ± 12.0 | [56.4 ; 95.0] | 0.880 [0.77 ; 1.00] | 0.278 |
| binaire_schizophrenie | aucune | knn | 17 | 74.3 ± 3.6 | [54.3 ; 95.0] | 0.847 [0.60 ; 1.00] | 0.310 |
| binaire_schizophrenie | aucune | lightgbm | 17 | 73.8 ± 3.2 | [53.8 ; 93.8] | 0.884 [0.69 ; 1.00] | 0.378 |
| binaire_schizophrenie | aucune | foret_aleatoire | 17 | 70.1 ± 0.0 | [47.1 ; 89.3] | 0.838 [0.59 ; 1.00] | 0.324 |
| binaire_schizophrenie | aucune | reference_majoritaire | 17 | 50.0 ± 0.0 | [50.0 ; 50.0] | 0.500 [0.50 ; 0.50] | 0.498 |
| multiclasse | aucune | reference_amplitude | 36 | 71.8 ± 3.9 | [56.8 ; 81.8] | 0.877 [0.84 ; 0.95] | 0.518 |
| multiclasse | aucune | regression_logistique | 36 | 71.2 ± 0.0 | [58.7 ; 83.8] | 0.886 [0.83 ; 0.94] | 0.500 |
| multiclasse | coral | lightgbm | 36 | 76.4 ± 3.9 | [61.9 ; 93.8] | 0.922 [0.87 ; 0.98] | 0.393 |
| multiclasse | coral | mlp | 36 | 75.5 ± 3.8 | [62.0 ; 89.5] | 0.902 [0.86 ; 0.97] | 0.422 |
| multiclasse | coral | xgboost | 36 | 74.1 ± 2.9 | [54.2 ; 89.0] | 0.910 [0.85 ; 0.97] | 0.417 |
| multiclasse | coral | regression_logistique | 36 | 68.8 ± 3.4 | [52.1 ; 82.5] | 0.874 [0.79 ; 0.95] | 0.506 |
| multiclasse | coral | knn | 36 | 65.7 ± 4.5 | [51.6 ; 80.9] | 0.877 [0.84 ; 0.96] | 0.478 |
| multiclasse | coral | svm | 36 | 65.7 ± 0.0 | [47.1 ; 82.3] | 0.873 [0.78 ; 0.96] | 0.457 |
| multiclasse | coral | lda | 36 | 61.4 ± 0.0 | [43.3 ; 77.9] | 0.874 [0.79 ; 0.95] | 0.492 |
| multiclasse | coral | reference_amplitude | 36 | 56.8 ± 2.8 | [42.3 ; 73.8] | 0.827 [0.75 ; 0.91] | 0.564 |
| multiclasse | coral | foret_aleatoire | 36 | 55.0 ± 5.8 | [36.6 ; 65.7] | 0.883 [0.82 ; 0.95] | 0.520 |
| multiclasse | filtrage | svm | 36 | 81.5 ± 2.4 | [70.3 ; 97.1] | 0.928 [0.84 ; 0.99] | 0.283 |
| multiclasse | filtrage | regression_logistique | 36 | 78.5 ± 5.2 | [62.8 ; 92.2] | 0.890 [0.80 ; 0.97] | 0.416 |
| multiclasse | filtrage | lda | 36 | 77.4 ± 0.9 | [62.6 ; 92.7] | 0.915 [0.82 ; 0.99] | 0.304 |
| multiclasse | filtrage | mlp | 36 | 75.9 ± 2.0 | [59.7 ; 91.3] | 0.909 [0.83 ; 0.98] | 0.346 |
| multiclasse | filtrage | lightgbm | 36 | 74.0 ± 3.4 | [58.9 ; 89.4] | 0.923 [0.87 ; 0.97] | 0.360 |
| multiclasse | filtrage | xgboost | 36 | 70.5 ± 2.2 | [56.0 ; 86.1] | 0.913 [0.86 ; 0.97] | 0.375 |
| multiclasse | filtrage | reference_amplitude | 36 | 61.4 ± 4.7 | [48.2 ; 77.9] | 0.803 [0.71 ; 0.89] | 0.579 |
| multiclasse | filtrage | foret_aleatoire | 36 | 52.6 ± 3.1 | [34.2 ; 65.1] | 0.894 [0.83 ; 0.95] | 0.494 |
| multiclasse | filtrage | knn | 36 | 49.9 ± 2.1 | [34.1 ; 63.7] | 0.797 [0.71 ; 0.89] | 0.634 |
| multiclasse | filtrage_coral | regression_logistique | 36 | 65.6 ± 1.4 | [49.6 ; 78.8] | 0.843 [0.76 ; 0.93] | 0.547 |
| multiclasse | filtrage_coral | mlp | 36 | 65.3 ± 8.3 | [47.8 ; 83.3] | 0.861 [0.82 ; 0.96] | 0.461 |
| multiclasse | filtrage_coral | lightgbm | 36 | 64.5 ± 2.7 | [46.1 ; 80.0] | 0.881 [0.81 ; 0.95] | 0.454 |
| multiclasse | filtrage_coral | svm | 36 | 64.1 ± 0.0 | [46.2 ; 80.7] | 0.842 [0.76 ; 0.93] | 0.504 |
| multiclasse | filtrage_coral | xgboost | 36 | 61.7 ± 0.9 | [44.6 ; 78.3] | 0.870 [0.80 ; 0.94] | 0.471 |
| multiclasse | filtrage_coral | reference_amplitude | 36 | 60.1 ± 1.9 | [46.7 ; 77.0] | 0.810 [0.72 ; 0.90] | 0.579 |
| multiclasse | filtrage_coral | lda | 36 | 58.6 ± 2.0 | [41.4 ; 76.2] | 0.833 [0.74 ; 0.92] | 0.538 |
| multiclasse | filtrage_coral | knn | 36 | 56.3 ± 0.9 | [39.5 ; 71.0] | 0.847 [0.76 ; 0.91] | 0.550 |
| multiclasse | filtrage_coral | foret_aleatoire | 36 | 53.3 ± 1.6 | [39.1 ; 69.2] | 0.873 [0.79 ; 0.94] | 0.531 |
| multiclasse | zscore | svm | 36 | 81.0 ± 1.6 | [65.3 ; 93.8] | 0.930 [0.86 ; 0.99] | 0.292 |
| multiclasse | zscore | lda | 36 | 78.0 ± 2.5 | [65.3 ; 93.8] | 0.909 [0.82 ; 0.97] | 0.353 |
| multiclasse | zscore | lightgbm | 36 | 76.6 ± 2.7 | [58.0 ; 88.9] | 0.943 [0.89 ; 0.98] | 0.347 |
| multiclasse | zscore | reference_amplitude | 36 | 76.0 ± 2.0 | [61.9 ; 89.6] | 0.890 [0.81 ; 0.97] | 0.429 |
| multiclasse | zscore | regression_logistique | 36 | 75.8 ± 0.9 | [61.9 ; 91.3] | 0.892 [0.80 ; 0.97] | 0.402 |
| multiclasse | zscore | mlp | 36 | 75.6 ± 0.9 | [65.3 ; 93.8] | 0.913 [0.82 ; 0.98] | 0.366 |
| multiclasse | zscore | xgboost | 36 | 74.1 ± 6.3 | [59.3 ; 88.6] | 0.938 [0.88 ; 0.98] | 0.348 |
| multiclasse | zscore | knn | 36 | 70.7 ± 2.5 | [56.8 ; 86.4] | 0.911 [0.85 ; 0.97] | 0.431 |
| multiclasse | zscore | foret_aleatoire | 36 | 68.1 ± 1.4 | [54.9 ; 84.6] | 0.930 [0.87 ; 0.97] | 0.392 |
| multiclasse | zscore | reference_majoritaire | 36 | 25.0 ± 0.0 | [25.0 ; 25.0] | 0.461 [0.46 ; 0.54] | 0.734 |
