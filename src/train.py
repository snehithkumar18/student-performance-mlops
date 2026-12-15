import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import generate_student_dataset

NUMERIC_FEATURES = [
    "hours_studied",
    "attendance_pct",
    "previous_scores",
    "sleep_hours",
    "tutoring_sessions",
]
CATEGORICAL_FEATURES = ["extracurricular"]
TARGET_COL = "performance_index"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def train_and_track(
    data_path: Path = Path("data/student_performance.csv"),
    artifact_dir: Path = Path("artifacts"),
    experiment_name: str = "student-performance-prediction",
) -> Tuple[Pipeline, Dict[str, object]]:
    """Train candidate models, track experiments in MLflow, and export the best model."""
    df = generate_student_dataset(data_path)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=120, max_depth=10, random_state=42),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=120, learning_rate=0.08, random_state=42),
    }

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(experiment_name)

    best_name = ""
    best_pipeline = None
    best_rmse = float("inf")
    best_metrics: Dict[str, object] = {}

    for name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        with mlflow.start_run(run_name=name):
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)

            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            mae = float(mean_absolute_error(y_test, preds))
            r2 = float(r2_score(y_test, preds))

            mlflow.log_param("model_type", name)
            mlflow.log_param("n_train_samples", len(X_train))
            mlflow.log_param("n_test_samples", len(X_test))
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("r2", r2)
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )

            if rmse < best_rmse:
                best_rmse = rmse
                best_name = name
                best_pipeline = pipeline
                best_metrics = {
                    "model_name": name,
                    "version": "1.0.0",
                    "rmse": round(rmse, 4),
                    "mae": round(mae, 4),
                    "r2": round(r2, 4),
                    "n_train_samples": len(X_train),
                    "n_test_samples": len(X_test),
                }

    assert best_pipeline is not None
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, artifact_dir / "model.joblib")
    with open(artifact_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(best_metrics, f, indent=2)

    print(f"Best model: {best_name} | Metrics: {json.dumps(best_metrics)}")
    return best_pipeline, best_metrics


if __name__ == "__main__":
    train_and_track()
