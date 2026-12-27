"""Train and compare CO(GT) regression models with MLflow tracking."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from src.air_quality.evaluation import compute_regression_metrics, format_metrics_summary
from src.air_quality.features import FEATURE_COLUMNS, TARGET_COLUMN, TARGET_UNIT
from src.air_quality.preprocessing import (
    PREPROCESSING_VERSION,
    build_feature_preprocessor,
    prepare_training_data,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "AirQualityUCI.csv"
DEFAULT_EXPORT_DIR = PROJECT_ROOT / "api" / "model"
EXPERIMENT_NAME = "air-quality-co-prediction"


def build_candidate_models(random_state: int = 42) -> list[tuple[str, object, dict[str, object]]]:
    """Return baseline and non-linear candidate models with hyperparameters."""
    return [
        ("LinearRegression", LinearRegression(), {"fit_intercept": True}),
        (
            "RandomForestRegressor",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=14,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            ),
            {
                "n_estimators": 200,
                "max_depth": 14,
                "min_samples_leaf": 2,
                "random_state": random_state,
            },
        ),
        (
            "GradientBoostingRegressor",
            GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                random_state=random_state,
            ),
            {
                "n_estimators": 200,
                "learning_rate": 0.05,
                "max_depth": 4,
                "random_state": random_state,
            },
        ),
    ]


def run_training(
    data_path: Path = DEFAULT_DATA_PATH,
    tracking_uri: str | None = None,
    test_size: float = 0.2,
    export_dir: Path | None = DEFAULT_EXPORT_DIR,
) -> list[dict[str, object]]:
    """Train all candidate models, log to MLflow, and optionally export champion."""
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    split = prepare_training_data(data_path, test_size=test_size)
    candidates = build_candidate_models()

    results: list[dict[str, object]] = []
    best_entry: dict[str, object] | None = None

    for model_name, estimator, params in candidates:
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_feature_preprocessor()),
                ("model", estimator),
            ]
        )

        with mlflow.start_run(run_name=model_name) as run:
            pipeline.fit(split.X_train, split.y_train)

            train_pred = pipeline.predict(split.X_train)
            test_pred = pipeline.predict(split.X_test)

            train_metrics = compute_regression_metrics(split.y_train, train_pred)
            test_metrics = compute_regression_metrics(split.y_test, test_pred)

            mlflow.log_params(
                {
                    "model_name": model_name,
                    "preprocessing_version": PREPROCESSING_VERSION,
                    "split_strategy": "chronological",
                    "test_size": test_size,
                    "n_train_rows": len(split.X_train),
                    "n_test_rows": len(split.X_test),
                    "n_features": len(FEATURE_COLUMNS),
                    **params,
                }
            )
            mlflow.log_metrics(
                {
                    "train_mae": train_metrics["mae"],
                    "train_rmse": train_metrics["rmse"],
                    "train_r2": train_metrics["r2"],
                    "test_mae": test_metrics["mae"],
                    "test_rmse": test_metrics["rmse"],
                    "test_r2": test_metrics["r2"],
                    # Canonical aliases for comparison
                    "mae": test_metrics["mae"],
                    "rmse": test_metrics["rmse"],
                    "r2": test_metrics["r2"],
                }
            )

            report = {
                "model_name": model_name,
                "target": TARGET_COLUMN,
                "unit": TARGET_UNIT,
                "features": list(FEATURE_COLUMNS),
                "preprocessing_version": PREPROCESSING_VERSION,
                "train_metrics": train_metrics,
                "test_metrics": test_metrics,
                "train_period": [
                    str(split.train_timestamps.min()),
                    str(split.train_timestamps.max()),
                ],
                "test_period": [
                    str(split.test_timestamps.min()),
                    str(split.test_timestamps.max()),
                ],
            }
            mlflow.log_dict(report, "evaluation_report.json")
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                input_example=split.X_train.head(3),
            )

            entry = {
                "run_id": run.info.run_id,
                "model_name": model_name,
                "pipeline": pipeline,
                **test_metrics,
                "train_metrics": train_metrics,
            }
            results.append(entry)

            if best_entry is None or float(entry["rmse"]) < float(best_entry["rmse"]):
                best_entry = entry

    print("\n=== Chronological Test Evaluation ===")
    print(format_metrics_summary(results))

    if export_dir is not None and best_entry is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        model_path = export_dir / "champion_model.joblib"
        metadata_path = export_dir / "model_metadata.json"

        joblib.dump(best_entry["pipeline"], model_path)
        metadata = {
            "model_name": best_entry["model_name"],
            "model_version": "champion",
            "mlflow_run_id": best_entry["run_id"],
            "target": TARGET_COLUMN,
            "unit": TARGET_UNIT,
            "features": list(FEATURE_COLUMNS),
            "preprocessing_version": PREPROCESSING_VERSION,
            "test_metrics": {
                "mae": best_entry["mae"],
                "rmse": best_entry["rmse"],
                "r2": best_entry["r2"],
            },
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"\nExported champion model ({best_entry['model_name']}) to {model_path}")

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Air Quality models with MLflow.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--no-export", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(
        data_path=args.data_path,
        tracking_uri=args.tracking_uri,
        test_size=args.test_size,
        export_dir=None if args.no_export else args.export_dir,
    )
