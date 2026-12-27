"""Tests for model training, evaluation metrics, and artifact persistence."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from src.air_quality.evaluation import compute_regression_metrics
from src.air_quality.preprocessing import build_feature_preprocessor, prepare_training_data

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "AirQualityUCI.csv"


def test_baseline_and_random_forest_training_and_persistence(tmp_path: Path) -> None:
    split = prepare_training_data(DATA_PATH, test_size=0.2)

    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_feature_preprocessor()),
            ("model", LinearRegression()),
        ]
    )
    lr_pipeline.fit(split.X_train, split.y_train)
    lr_preds = lr_pipeline.predict(split.X_test)

    assert np.all(np.isfinite(lr_preds))
    lr_metrics = compute_regression_metrics(split.y_test, lr_preds)
    assert set(lr_metrics.keys()) == {"mae", "rmse", "r2"}
    assert lr_metrics["mae"] > 0
    assert lr_metrics["rmse"] >= lr_metrics["mae"]

    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_feature_preprocessor()),
            ("model", RandomForestRegressor(n_estimators=20, max_depth=8, random_state=42)),
        ]
    )
    rf_pipeline.fit(split.X_train, split.y_train)
    rf_preds = rf_pipeline.predict(split.X_test)
    assert np.all(np.isfinite(rf_preds))

    model_file = tmp_path / "champion_model.joblib"
    joblib.dump(rf_pipeline, model_file)
    loaded = joblib.load(model_file)
    reloaded_preds = loaded.predict(split.X_test.head(5))
    assert np.allclose(rf_preds[:5], reloaded_preds)
