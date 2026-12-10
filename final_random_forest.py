import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from common import (
    TRACKING_URI, EXPERIMENT_NAME, RANDOM_STATE,
    get_splits, build_pipeline, evaluate, log_plots,
)

MODEL_NAME = "RandomForest_Churn_Final"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# 1. Meilleurs hyperparamètres (trial 29)
best_params = {
    "n_estimators": 187,
    "max_depth": 9,
    "min_samples_split": 13,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "class_weight": "balanced",
}

# 2. Données : mêmes splits que pour l'optimisation
X_train, X_val, X_test, y_train, y_val, y_test = get_splits()

# Train + Validation pour le réentraînement final
X_full = pd.concat([X_train, X_val])
y_full = pd.concat([y_train, y_val])

# 3. Entraînement final + évaluation sur le Test
with mlflow.start_run(run_name="final_RandomForest"):
    rf = RandomForestClassifier(**best_params, random_state=RANDOM_STATE, n_jobs=-1)
    pipeline = build_pipeline(rf)
    pipeline.fit(X_full, y_full)

    metrics = evaluate(pipeline, X_test, y_test)

    mlflow.log_params(best_params)
    mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
    log_plots(pipeline, X_test, y_test, prefix="test_")

    # Type Tree déclaré de confiance (modèle entraîné par nous-mêmes)
    model_info = mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="model",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )

    print("Métriques test :", metrics)

# 4. Enregistrement dans le registre MLflow
mlflow.register_model(model_uri=model_info.model_uri, name=MODEL_NAME)
print("Modèle enregistré :", MODEL_NAME)