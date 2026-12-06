#Prétraitement et évaluation communs aux deux membres du binôme.


import os
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = os.path.join("data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"
RANDOM_STATE = 42
N_TRIALS = 30


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df = df.drop(columns=["customerID"])
    # TotalCharges contient des espaces vides -> NaN -> médiane
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    # Encodage de la cible
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def get_splits(path=DATA_PATH):
    """Découpage 60% train / 20% validation / 20% test (stratifié)."""
    df = load_data(path)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_pipeline(model):
    """Prétraitement (normalisation + one-hot) + modèle.

    Le préprocesseur est ajusté uniquement sur les données d'entraînement
    (pas de fuite de données) et est sauvegardé avec le modèle dans MLflow.
    """
    numeric = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    categorical = [
        "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod",
    ]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline([("prep", pre), ("model", model)])


def evaluate(model, X, y):
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_proba),
    }


def log_plots(model, X, y, prefix=""):
    """Sauvegarde la courbe ROC et la matrice de confusion comme artéfacts MLflow."""
    with tempfile.TemporaryDirectory() as tmp:
        fig, ax = plt.subplots()
        RocCurveDisplay.from_estimator(model, X, y, ax=ax)
        roc_path = os.path.join(tmp, f"{prefix}roc_curve.png")
        fig.savefig(roc_path, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_estimator(model, X, y, ax=ax)
        cm_path = os.path.join(tmp, f"{prefix}confusion_matrix.png")
        fig.savefig(cm_path, bbox_inches="tight")
        plt.close(fig)

        mlflow.log_artifact(roc_path)
        mlflow.log_artifact(cm_path)