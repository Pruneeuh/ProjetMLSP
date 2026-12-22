# Entropies EEG et santé mentale

Projet IFT-7030 pour explorer des données EEG provenant de trois bases :

- Mumtaz : dépression ;
- Borisov : schizophrénie ;
- Sakib : anxiété.

Le programme prépare les données, extrait des caractéristiques entropiques, entraîne plusieurs
modèles de classification et produit une synthèse. Les résultats sont à vocation
de recherche : ils ne constituent pas un outil de diagnostic clinique.

## Données

Les données brutes doivent être placées dans `data_eeg/` avec cette structure :

```text
data_eeg/
  mumtaz/      fichiers EDF
  borisov/     norm.zip et sch.zip
  sakib/       fichiers MAT
```

Une donnée synthétique peut être utilisée pour tester le pipeline :

```bash
python outils/generer_donnees_test.py
python 00_pipeline.py --donnees data_eeg_test --rapide
```

Ces données ne représentent pas des sujets réels et n’ont aucune valeur clinique.

## Installation sur Valeria

Depuis la racine du dépôt, charger les modules logiciels :

```bash
module load StdEnv/2023 python/3.12.4 scipy-stack/2024a
module load cuda/12.6
```

Créer l’environnement :

```bash
python -m venv ~/venvs/projetmlsp-valeria
source ~/venvs/projetmlsp-valeria/bin/activate
python 00_package_installs.py
```

Après l’installation, activer l’environnement dans chaque nouvelle session :

```bash
source ~/venvs/projetmlsp-valeria/bin/activate
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
```

Vérifier les installations :

```bash
python -c 'import runpy; exec(runpy.run_path("00_package_installs.py")["SMOKE_TEST"])'
python -c "from eeg_gpu_entropies import detecter_cuda; detecter_cuda()"
```

Pour un noyau Jupyter :

```bash
python -m ipykernel install --user --name projetmlsp-valeria \
  --display-name "ProjetMLSP (Valeria)" \
  --env PYTHONPATH "" --env PYTHONHOME "" --env PYTHONNOUSERSITE 1
```

## Exécution

Lancer toute l’analyse standard :

```bash
python 00_pipeline.py
```

Lancer un essai rapide :

```bash
python 00_pipeline.py --rapide
```

Le mode rapide réduit les répétitions, le réglage des modèles et le nombre d’époques.
Ses résultats ne remplacent pas une exécution complète.

Exécuter seulement certaines étapes :

```bash
python 00_pipeline.py --etapes 5 6 10
```

Les étapes disponibles vont de 1 à 10 :

```text
1 chargement
2 contrôle qualité
3 extraction des caractéristiques
4 fusion et harmonisation
5 classification binaire
6 classification multiclasse
7 réseaux de neurones
8 statistiques
9 interprétabilité
10 synthèse
```

L’étape 7 n’est pas exécutée par défaut. Pour la demander :

```bash
python 00_pipeline.py --etapes 7 10
```

Les options propres à une étape sont disponibles avec :

```bash
python 05_classification_binaire.py --help
```

## Résultats

Les fichiers sont écrits dans `sorties/` et chaque exécution du pipeline possède son
propre journal sous `sorties/journal_pipeline_<date>/`.

Le lanceur réutilise les calculs compatibles lorsqu’ils sont disponibles.
Utiliser `--recalculer` pour forcer le recalcul des étapes 1 à 6.

## Options utiles

```bash
python 00_pipeline.py --workers 4
python 00_pipeline.py --cpu-entropies
python 00_pipeline.py --sans-rapids
python 00_pipeline.py --etapes 5 6 --recalculer
python 00_pipeline.py --avec-diagnostics-site
python 00_pipeline.py --validation-croisee
```

Les options de GPU sont accessibles selon le matériel disponible. Vérifier les journaux :
GPU détecté ne signifie pas que tous les modèles utilisent automatiquement le GPU.

## Points importants

- Les données proviennent de bases différentes : le score multiclasse peut aussi apprendre
  le site, le matériel ou le protocole.
- Les résultats utilisent une partition fixe par participant pour limiter les fuites.
- Les modèles sont évalués sur des fenêtres, mais une fenêtre n’est pas un participant
  indépendant.
- Les intervalles obtenus par bootstrap ne corrigent pas une petite taille d’échantillon.
- Les chargements de modèles `joblib` ne doivent être faits que depuis des sources fiables.
