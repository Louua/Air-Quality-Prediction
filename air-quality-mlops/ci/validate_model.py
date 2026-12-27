"""CI validation script to verify exported model integrity and inference."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import joblib

from src.air_quality.features import FEATURE_COLUMNS
from src.air_quality.preprocessing import prepare_training_data
from training.train_mlflow import run_training

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "AirQualityUCI.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "api" / "model" / "champion_model.joblib"


def validate_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    data_path: Path = DEFAULT_DATA_PATH,
    train_if_missing: bool = False,
) -> float:
    """Validate that the exported model loads and produces finite predictions."""
    if not model_path.exists():
        if not train_if_missing:
            raise FileNotFoundError(f"Model artifact not found at {model_path}")
        print("Model artifact missing; running training pipeline to generate champion model...")
        run_training(data_path=data_path, export_dir=model_path.parent)

    model = joblib.load(model_path)
    split = prepare_training_data(data_path, test_size=0.2)
    sample = split.X_test.iloc[[0]][list(FEATURE_COLUMNS)]
    prediction = float(model.predict(sample)[0])

    if not math.isfinite(prediction):
        raise ValueError(f"Model returned non-finite prediction: {prediction}")

    print(
        f"Validation passed: predicted CO(GT)={prediction:.4f} mg/m^3 "
        f"(actual={float(split.y_test.iloc[0]):.4f} mg/m^3)"
    )
    return prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate exported Air Quality model.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--train-if-missing", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    validate_model(
        model_path=args.model_path,
        data_path=args.data_path,
        train_if_missing=args.train_if_missing,
    )
