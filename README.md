# Prévision du PM2.5 avec un BiLSTM (G17)

Prévision journalière (horizon 1 jour) du PM2.5 à partir des 7 ou 14 jours précédents.

## Organisation

    data/raw/          combined_gee_pm25.csv, gee_features_daily.csv (non envoyés sur GitHub)
    data/processed/    cleaned_dataset.csv (généré)
    notebooks/         01_eda, 02_timeseries, 03_test_models
    src/               code source
    scripts/           scripts d'exécution
    folds/             folds temporels, spatiaux et standard (JSON)
    models/            modèles temporels et de test
    results/           tableaux de résultats
    figures/           graphiques
    reports/           rapport final
    presentation/      slides.pdf

En plus du template : `eda.py`, `training.py`, `tuning.py`, `consolidate.py` dans `src/`,
`run_preprocessing.py` et `verifier.py` dans `scripts/`, le dossier `models/`.

## Exécution (depuis la racine)

    pip install -r requirements.txt
    python scripts/run_preprocessing.py      # nettoyage et folds
    python scripts/run_eda.py                # analyse exploratoire
    python scripts/run_training.py --tune    # Optuna (50 essais)
    python scripts/run_training.py           # entraînements (reprise automatique, ~1 h sur CPU)
    python scripts/run_evaluation.py         # results.csv et comparisons.csv
    python scripts/run_ablation.py           # ablation.csv
    python scripts/run_explicability.py      # feature_importance.csv et ranking_stability.csv

Sur une autre machine, les chiffres peuvent varier légèrement. Le dossier `cache/` n'est pas
versionné : sans lui, un nouveau lancement réentraîne tout.

Note : le seuil de 100 mesures par station a été reconstitué à partir du fichier nettoyé
(toute valeur de 90 à 102 donne le même résultat).
