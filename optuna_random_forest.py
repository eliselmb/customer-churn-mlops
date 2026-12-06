#Optimisation Optuna + MLflow du Random Forest (branche feat/optuna-random-forest)

import mlflow
import mlflow.sklearn
import optuna
from sklearn.ensemble import RandomForestClassifier

from common import (
    EXPERIMENT_NAME, N_TRIALS, RANDOM_STATE, TRACKING_URI,
    build_pipeline, evaluate, get_splits, log_plots,
)

STUDY_NAME = "study_RandomForest"

mlflow.set_tracking_uri(uri=TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

X_train, X_val, X_test, y_train, y_val, y_test = get_splits()


def objective(trial):
    # a. Hyperparamètres proposés par Optuna
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }
    # Child run : un par trial
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        # b-c. Construction et entraînement sur Train
        model = build_pipeline(
            RandomForestClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1)
        )
        model.fit(X_train, y_train)
        # d-e. Prédictions et métriques sur Validation
        metrics = evaluate(model, X_val, y_val)

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model", skops_trusted_types=["sklearn.tree._tree.Tree"])
        log_plots(model, X_val, y_val)
    return metrics["f1"]


def log_f1_progress(study, trial):
    """Appelé après chaque trial (parent run actif) -> courbe d'évolution du F1."""
    mlflow.log_metric("trial_f1", trial.value, step=trial.number)
    mlflow.log_metric("best_f1_so_far", study.best_value, step=trial.number)


if __name__ == "__main__":
    with mlflow.start_run(run_name=STUDY_NAME):
        study = optuna.create_study(
            study_name=STUDY_NAME,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
            storage="sqlite:///optuna.db",
            load_if_exists=True,
        )
        study.optimize(objective, n_trials=N_TRIALS, callbacks=[log_f1_progress])

        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_f1", study.best_value)
        print("Meilleur F1 (validation) :", study.best_value)
        print("Meilleurs hyperparamètres :", study.best_params)