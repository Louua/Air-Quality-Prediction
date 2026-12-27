"""Quick experiment script using MLflow scikit-learn autologging."""

from __future__ import annotations

import os
from pathlib import Path

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.air_quality.evaluation import compute_regression_metrics
from src.air_quality.preprocessing import build_feature_preprocessor, prepare_training_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "AirQualityUCI.csv"


def main() -> None:
    uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("air-quality-co-autolog")
    mlflow.sklearn.autolog(log_input_examples=True)

    split = prepare_training_data(DEFAULT_DATA_PATH, test_size=0.2)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_feature_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=150,
                    max_depth=12,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    with mlflow.start_run(run_name="RandomForest-Autolog"):
        pipeline.fit(split.X_train, split.y_train)
        preds = pipeline.predict(split.X_test)
        metrics = compute_regression_metrics(split.y_test, preds)
        mlflow.log_metrics(
            {
                "test_mae": metrics["mae"],
                "test_rmse": metrics["rmse"],
                "test_r2": metrics["r2"],
            }
        )
        print("Autolog run complete. Test metrics:", metrics)


if __name__ == "__main__":
    main()
