# Synthèse des résultats

Moyenne ± écart-type sur les répétitions ; IC 95 % bootstrap par sujet (probabilités moyennées sur les répétitions). Les métriques par classe et leurs IC de rappel sont dans metriques_par_classe.csv. Les IC conditionnent sur les prédictions disponibles et ne comprennent pas toute l'incertitude d'entraînement ou de sélection du modèle.

La base et le trouble sont confondus en multiclasse : l'harmonisation ne démontre pas une généralisation clinique. Les étiquettes d'anxiété proviennent du dépistage GAD-7. Les explications SHAP décrivent le modèle et ne démontrent pas de causalité.

Les résultats test 80/20 portent sur les mêmes sujets test pour toutes les répétitions ; la sélection du meilleur modèle sur ce test rend sa performance optimiste.
SHAP de 09 : vérifier interpretabilite.json pour la provenance et la portée ; les anciennes sorties peuvent concerner d'autres modèles (source : /home/ulaval.ca/kebel33/work/ProjetMLSP-updated/sorties/09_interpretabilite/20261206_020046_309123_entropies).

| Tâche | Harmonisation | Modèle | n | Exact. équilibrée (%) | IC 95 % (%) | AUC [IC 95 %] | Brier |
|---|---|---|---|---|---|---|---|
| binaire_anxiete | aucune | lda | 8 | 76.7 ± 5.8 | [50.0 ; 100.0] | 0.756 [0.33 ; 1.00] | 0.443 |
| binaire_anxiete | aucune | knn | 8 | 75.6 ± 17.1 | [70.0 ; 100.0] | 0.800 [0.40 ; 1.00] | 0.457 |
| binaire_anxiete | aucune | svm | 8 | 73.3 ± 5.8 | [50.0 ; 91.7] | 0.800 [0.33 ; 1.00] | 0.508 |
| binaire_anxiete | aucune | regression_logistique | 8 | 70.0 ± 10.0 | [50.0 ; 91.7] | 0.800 [0.33 ; 1.00] | 0.584 |
| binaire_anxiete | aucune | mlp | 8 | 70.0 ± 10.0 | [50.0 ; 80.0] | 0.644 [0.40 ; 1.00] | 0.584 |
| binaire_anxiete | aucune | reference_amplitude | 8 | 66.7 ± 11.5 | [50.0 ; 80.0] | 0.778 [0.25 ; 1.00] | 0.506 |
| binaire_anxiete | aucune | reference_majoritaire | 8 | 50.0 ± 0.0 | [50.0 ; 50.0] | 0.500 [0.50 ; 0.50] | 0.470 |
| binaire_anxiete | aucune | xgboost | 8 | 42.2 ± 9.6 | [7.1 ; 75.0] | 0.444 [0.13 ; 1.00] | 0.607 |
| binaire_anxiete | aucune | lightgbm | 8 | 41.1 ± 3.8 | [12.5 ; 85.8] | 0.511 [0.00 ; 1.00] | 0.615 |
| binaire_anxiete | aucune | foret_aleatoire | 8 | 40.0 ± 5.8 | [14.3 ; 87.5] | 0.444 [0.00 ; 1.00] | 0.523 |
| binaire_depression | aucune | knn | 11 | 94.4 ± 4.8 | [100.0 ; 100.0] | 1.000 [1.00 ; 1.00] | 0.098 |
| binaire_depression | aucune | mlp | 11 | 93.9 ± 5.4 | [75.0 ; 100.0] | 1.000 [1.00 ; 1.00] | 0.098 |
| binaire_depression | aucune | foret_aleatoire | 11 | 90.0 ± 0.0 | [66.7 ; 100.0] | 0.978 [0.83 ; 1.00] | 0.190 |
| binaire_depression | aucune | svm | 11 | 87.8 ± 5.4 | [100.0 ; 100.0] | 0.978 [1.00 ; 1.00] | 0.161 |
| binaire_depression | aucune | lda | 11 | 84.4 ± 4.8 | [66.7 ; 100.0] | 0.967 [0.80 ; 1.00] | 0.220 |
| binaire_depression | aucune | regression_logistique | 11 | 83.9 ± 5.4 | [66.7 ; 100.0] | 0.978 [0.80 ; 1.00] | 0.148 |
| binaire_depression | aucune | reference_amplitude | 11 | 83.3 ± 5.8 | [50.0 ; 100.0] | 0.989 [1.00 ; 1.00] | 0.203 |
| binaire_depression | aucune | xgboost | 11 | 77.2 ± 4.8 | [41.1 ; 100.0] | 0.933 [0.71 ; 1.00] | 0.198 |
| binaire_depression | aucune | lightgbm | 11 | 77.2 ± 4.8 | [41.1 ; 100.0] | 0.944 [0.71 ; 1.00] | 0.210 |
| binaire_depression | aucune | reference_majoritaire | 11 | 50.0 ± 0.0 | [50.0 ; 50.0] | 0.433 [0.19 ; 0.73] | 0.500 |
| binaire_depression | aucune | reference_canaux_origine | 11 | 100.0 ± 0.0 | [100.0 ; 100.0] | 1.000 [1.00 ; 1.00] | 0.047 |
| binaire_schizophrenie | aucune | svm | 17 | 81.9 ± 0.0 | [61.4 ; 100.0] | 0.801 [0.53 ; 1.00] | 0.347 |
| binaire_schizophrenie | aucune | lda | 17 | 81.9 ± 0.0 | [61.4 ; 100.0] | 0.819 [0.54 ; 1.00] | 0.344 |
| binaire_schizophrenie | aucune | mlp | 17 | 79.9 ± 3.6 | [61.4 ; 100.0] | 0.838 [0.60 ; 1.00] | 0.342 |
| binaire_schizophrenie | aucune | regression_logistique | 17 | 78.2 ± 6.4 | [61.4 ; 100.0] | 0.796 [0.55 ; 1.00] | 0.352 |
| binaire_schizophrenie | aucune | knn | 17 | 76.4 ± 5.6 | [56.4 ; 95.0] | 0.884 [0.69 ; 1.00] | 0.298 |
| binaire_schizophrenie | aucune | xgboost | 17 | 75.7 ± 0.0 | [53.8 ; 93.8] | 0.866 [0.65 ; 1.00] | 0.354 |
| binaire_schizophrenie | aucune | reference_amplitude | 17 | 74.8 ± 12.0 | [56.4 ; 95.0] | 0.880 [0.77 ; 1.00] | 0.278 |
| binaire_schizophrenie | aucune | lightgbm | 17 | 73.8 ± 3.2 | [53.8 ; 93.8] | 0.884 [0.73 ; 1.00] | 0.392 |
| binaire_schizophrenie | aucune | foret_aleatoire | 17 | 70.1 ± 0.0 | [47.1 ; 89.3] | 0.838 [0.61 ; 1.00] | 0.343 |
| binaire_schizophrenie | aucune | reference_majoritaire | 17 | 50.0 ± 0.0 | [50.0 ; 50.0] | 0.500 [0.50 ; 0.50] | 0.498 |
| multiclasse | aucune | regression_logistique | 36 | 73.2 ± 0.0 | [58.5 ; 87.5] | 0.883 [0.82 ; 0.95] | 0.473 |
| multiclasse | aucune | reference_amplitude | 36 | 71.8 ± 3.9 | [56.8 ; 81.8] | 0.877 [0.84 ; 0.95] | 0.518 |
| multiclasse | coral | mlp | 36 | 68.7 ± 3.4 | [58.1 ; 88.9] | 0.884 [0.84 ; 0.96] | 0.446 |
| multiclasse | coral | lightgbm | 36 | 67.5 ± 3.3 | [47.8 ; 83.1] | 0.877 [0.81 ; 0.95] | 0.457 |
| multiclasse | coral | knn | 36 | 67.0 ± 2.0 | [49.7 ; 79.9] | 0.865 [0.78 ; 0.95] | 0.494 |
| multiclasse | coral | xgboost | 36 | 65.4 ± 0.9 | [47.8 ; 83.1] | 0.885 [0.81 ; 0.95] | 0.438 |
| multiclasse | coral | regression_logistique | 36 | 62.3 ± 0.0 | [47.6 ; 78.1] | 0.819 [0.71 ; 0.92] | 0.544 |
| multiclasse | coral | svm | 36 | 60.2 ± 0.9 | [41.6 ; 77.2] | 0.814 [0.71 ; 0.92] | 0.518 |
| multiclasse | coral | reference_amplitude | 36 | 56.8 ± 2.8 | [42.3 ; 73.8] | 0.827 [0.75 ; 0.91] | 0.564 |
| multiclasse | coral | lda | 36 | 53.1 ± 0.9 | [36.1 ; 70.4] | 0.798 [0.68 ; 0.91] | 0.557 |
| multiclasse | coral | foret_aleatoire | 36 | 47.3 ± 2.9 | [35.0 ; 64.4] | 0.857 [0.79 ; 0.94] | 0.543 |
| multiclasse | filtrage | svm | 36 | 72.6 ± 3.8 | [60.6 ; 91.0] | 0.896 [0.82 ; 0.97] | 0.373 |
| multiclasse | filtrage | regression_logistique | 36 | 70.0 ± 0.2 | [55.2 ; 86.3] | 0.843 [0.75 ; 0.93] | 0.471 |
| multiclasse | filtrage | lightgbm | 36 | 68.7 ± 2.5 | [54.7 ; 81.2] | 0.887 [0.82 ; 0.95] | 0.421 |
| multiclasse | filtrage | mlp | 36 | 68.2 ± 2.1 | [47.6 ; 81.5] | 0.883 [0.80 ; 0.96] | 0.410 |
| multiclasse | filtrage | xgboost | 36 | 63.4 ± 3.3 | [44.8 ; 75.7] | 0.887 [0.81 ; 0.96] | 0.424 |
| multiclasse | filtrage | reference_amplitude | 36 | 61.4 ± 4.7 | [48.2 ; 77.9] | 0.803 [0.71 ; 0.89] | 0.579 |
| multiclasse | filtrage | lda | 36 | 60.2 ± 4.5 | [47.1 ; 68.4] | 0.853 [0.75 ; 0.94] | 0.445 |
| multiclasse | filtrage | knn | 36 | 49.0 ± 5.2 | [29.4 ; 50.0] | 0.826 [0.76 ; 0.92] | 0.609 |
| multiclasse | filtrage | foret_aleatoire | 36 | 44.2 ± 2.5 | [32.4 ; 50.0] | 0.875 [0.81 ; 0.93] | 0.520 |
| multiclasse | filtrage_coral | mlp | 36 | 66.1 ± 6.3 | [49.2 ; 80.8] | 0.840 [0.76 ; 0.94] | 0.485 |
| multiclasse | filtrage_coral | xgboost | 36 | 64.8 ± 1.6 | [50.0 ; 81.5] | 0.841 [0.76 ; 0.92] | 0.497 |
| multiclasse | filtrage_coral | lightgbm | 36 | 62.4 ± 0.6 | [46.8 ; 79.8] | 0.852 [0.77 ; 0.93] | 0.478 |
| multiclasse | filtrage_coral | reference_amplitude | 36 | 60.1 ± 1.9 | [46.7 ; 77.0] | 0.810 [0.72 ; 0.90] | 0.579 |
| multiclasse | filtrage_coral | regression_logistique | 36 | 60.0 ± 2.0 | [45.9 ; 73.7] | 0.801 [0.70 ; 0.90] | 0.558 |
| multiclasse | filtrage_coral | svm | 36 | 55.5 ± 0.9 | [40.8 ; 71.0] | 0.799 [0.71 ; 0.90] | 0.538 |
| multiclasse | filtrage_coral | knn | 36 | 55.0 ± 8.0 | [34.1 ; 63.3] | 0.841 [0.76 ; 0.93] | 0.531 |
| multiclasse | filtrage_coral | lda | 36 | 54.5 ± 0.0 | [38.9 ; 70.6] | 0.778 [0.67 ; 0.88] | 0.577 |
| multiclasse | filtrage_coral | foret_aleatoire | 36 | 44.2 ± 2.5 | [32.4 ; 50.0] | 0.830 [0.74 ; 0.91] | 0.571 |
| multiclasse | zscore | reference_amplitude | 36 | 76.0 ± 2.0 | [61.9 ; 89.6] | 0.890 [0.81 ; 0.97] | 0.429 |
| multiclasse | zscore | xgboost | 36 | 74.7 ± 3.0 | [59.7 ; 90.0] | 0.929 [0.87 ; 0.98] | 0.374 |
| multiclasse | zscore | knn | 36 | 73.9 ± 1.6 | [55.2 ; 84.7] | 0.921 [0.87 ; 0.98] | 0.415 |
| multiclasse | zscore | lightgbm | 36 | 73.0 ± 1.4 | [58.0 ; 88.4] | 0.929 [0.88 ; 0.98] | 0.392 |
| multiclasse | zscore | mlp | 36 | 71.3 ± 6.0 | [60.3 ; 89.2] | 0.897 [0.81 ; 0.97] | 0.413 |
| multiclasse | zscore | regression_logistique | 36 | 71.2 ± 1.3 | [55.7 ; 86.7] | 0.862 [0.77 ; 0.94] | 0.456 |
| multiclasse | zscore | foret_aleatoire | 36 | 67.2 ± 3.4 | [51.2 ; 78.4] | 0.924 [0.87 ; 0.97] | 0.408 |
| multiclasse | zscore | svm | 36 | 67.0 ± 4.4 | [54.4 ; 81.7] | 0.888 [0.80 ; 0.96] | 0.398 |
| multiclasse | zscore | lda | 36 | 65.9 ± 8.8 | [60.0 ; 86.7] | 0.890 [0.81 ; 0.96] | 0.414 |
| multiclasse | zscore | reference_majoritaire | 36 | 25.0 ± 0.0 | [25.0 ; 25.0] | 0.461 [0.46 ; 0.54] | 0.734 |
