"""Tests for FastAPI /health and /predict endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from api.app import create_app
from src.air_quality.features import TARGET_COLUMN, TARGET_UNIT
from src.air_quality.preprocessing import build_feature_preprocessor, prepare_training_data

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "AirQualityUCI.csv"

VALID_PAYLOAD = {
    "PT08.S1(CO)": 1360.0,
    "C6H6(GT)": 11.9,
    "PT08.S2(NMHC)": 1046.0,
    "NOx(GT)": 166.0,
    "PT08.S3(NOx)": 1056.0,
    "NO2(GT)": 113.0,
    "PT08.S4(NO2)": 1692.0,
    "PT08.S5(O3)": 1268.0,
    "T": 13.6,
    "RH": 48.9,
    "AH": 0.7578,
    "hour": 18,
    "day_of_week": 2,
    "month": 3,
    "is_weekend": 0,
}


@pytest.fixture()
def api_client(tmp_path: Path) -> TestClient:
    split = prepare_training_data(DATA_PATH, test_size=0.2)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_feature_preprocessor()),
            ("model", LinearRegression()),
        ]
    )
    pipeline.fit(split.X_train, split.y_train)

    model_path = tmp_path / "champion_model.joblib"
    metadata_path = tmp_path / "model_metadata.json"
    joblib.dump(pipeline, model_path)
    metadata_path.write_text(json.dumps({"model_version": "champion"}), encoding="utf-8")

    app = create_app(model_path=model_path, metadata_path=metadata_path)
    with TestClient(app) as client:
        yield client


def test_health_endpoint(api_client: TestClient) -> None:
    response = api_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "champion"
    assert body["target"] == TARGET_COLUMN
    assert body["unit"] == TARGET_UNIT


def test_predict_valid_request(api_client: TestClient) -> None:
    response = api_client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["prediction"], float)
    assert body["target"] == TARGET_COLUMN
    assert body["unit"] == TARGET_UNIT
    assert body["model_version"] == "champion"


def test_predict_missing_field_returns_422(api_client: TestClient) -> None:
    incomplete = dict(VALID_PAYLOAD)
    incomplete.pop("PT08.S1(CO)")
    response = api_client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_predict_invalid_type_or_range_returns_422(api_client: TestClient) -> None:
    invalid = dict(VALID_PAYLOAD)
    invalid["hour"] = 25
    response = api_client.post("/predict", json=invalid)
    assert response.status_code == 422
