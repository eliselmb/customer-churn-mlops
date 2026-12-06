import mlflow
import mlflow.sklearn
import optuna
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from common import (
    TRACKING_URI,
    EXPERIMENT_NAME,
    RANDOM_STATE,
    N_TRIALS,
    get_splits,
    build_pipeline,
    evaluate,
    log_plots,
)

# Connexion au serveur MLflow et choix de l'expérience
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# Chargement des données (découpage commun)
X_train, X_val, X_test, y_train, y_val, y_test = get_splits()


def objective(trial):
    params = {
        "C": trial.suggest_float("C", 0.001, 100, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "penalty": "l2",
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "max_iter": 1000,
    }

    # Un run enfant par trial
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        clf = LogisticRegression(**params, random_state=RANDOM_STATE)
        model = build_pipeline(clf)
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_val, y_val)

        # Enregistrement dans MLflow
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model")
        log_plots(model, X_val, y_val)

    return metrics["f1"]


def log_progress(study, trial):
    """Appelée après chaque trial : alimente la courbe du F1 dans le run parent."""
    mlflow.log_metric("trial_f1", trial.value, step=trial.number)
    mlflow.log_metric("best_f1_so_far", study.best_value, step=trial.number)


if __name__ == "__main__":
    # Run parent : contient l'étude Optuna et les 30 trials
    with mlflow.start_run(run_name="study_LogisticRegression"):
        study = optuna.create_study(
            study_name="study_LogisticRegression",
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )
        study.optimize(objective, n_trials=N_TRIALS, callbacks=[log_progress])

        # Meilleurs résultats, enregistrés dans le run parent
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_param("best_trial", study.best_trial.number)
        mlflow.log_metric("best_f1", study.best_value)

    print("Meilleur trial :", study.best_trial.number)
    print("F1 validation  :", study.best_value)
    print("Hyperparamètres:", study.best_params)
