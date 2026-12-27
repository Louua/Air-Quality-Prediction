"""FastAPI prediction service for UCI Air Quality CO(GT) estimation."""

from __future__ import annotations

import json
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.air_quality.features import FEATURE_COLUMNS, TARGET_COLUMN, TARGET_UNIT

API_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = API_DIR / "model" / "champion_model.joblib"
DEFAULT_METADATA_PATH = API_DIR / "model" / "model_metadata.json"


class AirQualityFeatures(BaseModel):
    """Exact contemporaneous sensor, environmental, and time features."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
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
        },
    )

    pt08_s1_co: float = Field(..., alias="PT08.S1(CO)", gt=0)
    c6h6_gt: float = Field(..., alias="C6H6(GT)", ge=0)
    pt08_s2_nmhc: float = Field(..., alias="PT08.S2(NMHC)", gt=0)
    nox_gt: float = Field(..., alias="NOx(GT)", ge=0)
    pt08_s3_nox: float = Field(..., alias="PT08.S3(NOx)", gt=0)
    no2_gt: float = Field(..., alias="NO2(GT)", ge=0)
    pt08_s4_no2: float = Field(..., alias="PT08.S4(NO2)", gt=0)
    pt08_s5_o3: float = Field(..., alias="PT08.S5(O3)", gt=0)
    temperature: float = Field(..., alias="T", ge=-50, le=70)
    relative_humidity: float = Field(..., alias="RH", ge=0, le=100)
    absolute_humidity: float = Field(..., alias="AH", ge=0)
    hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    month: int = Field(..., ge=1, le=12)
    is_weekend: int = Field(..., ge=0, le=1)

    @field_validator("*", mode="after")
    @classmethod
    def check_finite(cls, value: float | int) -> float | int:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Feature values must be finite numbers.")
        return value

    def to_feature_dataframe(self) -> pd.DataFrame:
        """Convert validated payload to a DataFrame in the exact training feature order."""
        row = self.model_dump(by_alias=True)
        return pd.DataFrame([[row[col] for col in FEATURE_COLUMNS]], columns=list(FEATURE_COLUMNS))


class PredictionResponse(BaseModel):
    prediction: float
    target: str = TARGET_COLUMN
    unit: str = TARGET_UNIT
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    target: str = TARGET_COLUMN
    unit: str = TARGET_UNIT


def load_model_bundle(
    model_path: Path | None = None,
    metadata_path: Path | None = None,
) -> tuple[object | None, dict[str, object]]:
    """Load exported model and metadata if available."""
    resolved_model_path = Path(os.getenv("MODEL_PATH", str(model_path or DEFAULT_MODEL_PATH)))
    resolved_meta_path = Path(
        os.getenv("MODEL_METADATA_PATH", str(metadata_path or DEFAULT_METADATA_PATH))
    )

    metadata: dict[str, object] = {"model_version": "unavailable"}
    if resolved_meta_path.exists():
        metadata = json.loads(resolved_meta_path.read_text(encoding="utf-8"))

    if not resolved_model_path.exists():
        return None, metadata

    model = joblib.load(resolved_model_path)
    if "model_version" not in metadata:
        metadata["model_version"] = "champion"
    return model, metadata


def create_app(
    model_path: Path | None = None,
    metadata_path: Path | None = None,
) -> FastAPI:
    """Application factory for FastAPI (facilitates testing and serving)."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        model, metadata = load_model_bundle(model_path=model_path, metadata_path=metadata_path)
        application.state.model = model
        application.state.metadata = metadata
        yield

    application = FastAPI(
        title="Air Quality CO(GT) Prediction API",
        description="Estimate hourly Carbon Monoxide (CO) concentration from UCI Air Quality sensor and environmental measurements.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        model = getattr(application.state, "model", None)
        metadata = getattr(application.state, "metadata", {})
        is_loaded = model is not None
        return HealthResponse(
            status="ok" if is_loaded else "degraded",
            model_loaded=is_loaded,
            model_version=str(metadata.get("model_version", "champion" if is_loaded else "unavailable")),
        )

    @application.post("/predict", response_model=PredictionResponse)
    def predict(features: AirQualityFeatures) -> PredictionResponse:
        model = getattr(application.state, "model", None)
        metadata = getattr(application.state, "metadata", {})
        if model is None:
            raise HTTPException(
                status_code=503,
                detail="Model artifact is not loaded. Train or export champion_model.joblib first.",
            )

        input_df = features.to_feature_dataframe()
        raw_pred = model.predict(input_df)
        pred_value = float(raw_pred[0])
        if not math.isfinite(pred_value):
            raise HTTPException(status_code=500, detail="Model returned a non-finite prediction.")

        return PredictionResponse(
            prediction=round(pred_value, 4),
            target=TARGET_COLUMN,
            unit=TARGET_UNIT,
            model_version=str(metadata.get("model_version", "champion")),
        )

    return application


app = create_app()
