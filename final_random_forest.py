import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from common import (
    TRACKING_URI,
    EXPERIMENT_NAME,
    RANDOM_STATE,
    get_splits,
    build_pipeline,
    evaluate,
    log_plots,
)

RANDOM_FOREST_BEST_MODEL = "churn-random-forest"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# a. Meilleurs hyperparamètres (trial 29)
best_params = {
    "n_estimators": 187,
    "max_depth": 9,
    "min_samples_split": 13,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "class_weight": "balanced",
}

# b. Réentraînement sur Train + Validation
X_train, X_val, X_test, y_train, y_val, y_test = get_splits()
X_trval = pd.concat([X_train, X_val])
y_trval = pd.concat([y_train, y_val])

with mlflow.start_run(run_name="final_RandomForest"):
    clf = RandomForestClassifier(**best_params, random_state=RANDOM_STATE)
    model = build_pipeline(clf)
    model.fit(X_trval, y_trval)

    # c. + d. Évaluation sur Test et métriques
    metrics = evaluate(model, X_test, y_test)

    mlflow.log_params(best_params)
    mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
    log_plots(model, X_test, y_test, prefix="test_")
    info = mlflow.sklearn.log_model(model, name="model")

    print("Métriques test :", {k: round(v, 4) for k, v in metrics.items()})

# e. Enregistrement dans le registre MLflow
mlflow.register_model(model_uri=info.model_uri, name=RANDOM_FOREST_BEST_MODEL)
print(f"Modèle enregistré sous '{RANDOM_FOREST_BEST_MODEL}'")