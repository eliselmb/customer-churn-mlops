# customer-churn-mlops

TP Gestion de projet IA : prédiction du désabonnement client (Telco Customer Churn) avec GitHub, Optuna et MLflow.

- Élise Lambe (`eliselmb`) : Random Forest, branche `feat/optuna-random-forest`
- Héloïse Rethore (`rethoreh`) : Logistic Regression, branche `feat/optuna-logistic-regression`

## Installation

```bash
git clone https://github.com/eliselmb/customer-churn-mlops.git
cd customer-churn-mlops
conda create -n mlflow-env python=3.12
conda activate mlflow-env
pip install -r requirements.txt
```

Placer le dataset Kaggle dans `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` (dossier non versionné).

## Serveur MLflow

Dans un terminal séparé, à laisser ouvert, depuis la racine du projet :

```bash
conda activate mlflow-env
mlflow ui
```

Interface : http://127.0.0.1:5000, expérience `Telco_Customer_Churn_Optuna`.
`mlflow.db` et `mlartifacts/` sont créés dans le dossier où le serveur est lancé : le relancer au même endroit pour retrouver les résultats.

## Reproduire le meilleur modèle

Serveur lancé, dans un autre terminal :

```bash
python optuna_random_forest.py          # étude study_RandomForest (30 trials)
python optuna_logistic_regression.py    # étude study_LogisticRegression (30 trials)
python final_random_forest.py           # réentraînement, test, enregistrement dans le Registry
```

Le modèle final est enregistré sous le nom `RandomForest_Churn_Final` (onglet *Model registry*).
Pour repartir de zéro, supprimer `optuna.db` (sinon les études reprennent).

## Résultats

| | F1 validation | Meilleur trial |
|---|---|---|
| Random Forest | 0,6286 | 29 |
| Logistic Regression | 0,6271 | 25 |

Modèle retenu : Random Forest (meilleur F1). Sur le test : F1 0,6237, accuracy 0,7516, precision 0,5216, recall 0,7754, ROC-AUC 0,8405.
