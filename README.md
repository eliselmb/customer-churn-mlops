# Customer Churn MLOps

Prédiction du désabonnement des clients d'un opérateur téléphonique
(dataset Telco Customer Churn) avec GitHub, Optuna et MLflow.
Deux modèles sont optimisés et comparés : Random Forest et Logistic Regression.

## Installation

```bash
conda create -n mlflow-env python=3.12
conda activate mlflow-env
pip install -r requirements.txt
```

Placer le dataset Kaggle dans `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`
(le dossier `data/` n'est pas versionné).

## Configuration du serveur MLflow

Depuis la racine du dépôt, dans un terminal dédié à laisser ouvert :

```bash
conda activate mlflow-env
mlflow ui
```

L'interface est disponible sur http://127.0.0.1:5000 (backend SQLite local, fichier `mlflow.db`).
Les scripts s'y connectent avec `mlflow.set_tracking_uri("http://127.0.0.1:5000")`
et enregistrent tous leurs runs dans l'expérience `Telco_Customer_Churn_Optuna`.
Le serveur doit être démarré avant de lancer un script.

## Organisation du code

- `common.py` : prétraitement et évaluation communs (découpage stratifié
  60 % train / 20 % validation / 20 % test, `random_state=42`).
- `optuna_random_forest.py` : optimisation du Random Forest (30 trials).
- `optuna_logistic_regression.py` : optimisation de la Logistic Regression (30 trials).
- `final_random_forest.py` : évaluation finale du meilleur modèle et enregistrement dans le Registry.

Chaque optimisation crée un run parent (`study_...`) et un run enfant par trial,
avec les paramètres, les métriques (accuracy, precision, recall, F1, ROC-AUC),
le modèle, la courbe ROC et la matrice de confusion. Le F1-score sur la validation est maximisé.

## Reproduire le meilleur modèle

Meilleure configuration retenue : Random Forest, trial 29
(`n_estimators=187`, `max_depth=9`, `min_samples_split=13`,
`min_samples_leaf=1`, `max_features=sqrt`, `class_weight=balanced`).

1. Démarrer le serveur MLflow (voir ci-dessus).
2. Dans un second terminal, avec `mlflow-env` activé, depuis la racine du dépôt :

```bash
python final_random_forest.py
```

Le script réentraîne le modèle sur Train + Validation avec ces hyperparamètres,
l'évalue sur le jeu de Test (jamais utilisé pendant l'optimisation), puis
l'enregistre dans le Model Registry MLflow sous le nom `RandomForest_Churn_Final`.

Remarque : le type `sklearn.tree._tree.Tree` est déclaré de confiance
(`skops_trusted_types`) lors de la sauvegarde du modèle, car MLflow refuse par défaut
de sérialiser les arbres du Random Forest.
