"""Export the champion model from MLflow into api/model/ for Docker serving."""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from registry.load_champion import load_champion_model
from src.air_quality.features import FEATURE_COLUMNS, TARGET_COLUMN, TARGET_UNIT
from src.air_quality.preprocessing import PREPROCESSING_VERSION

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = PROJECT_ROOT / "api" / "model"


def export_champion_model(export_dir: Path = EXPORT_DIR) -> Path:
    """Save the champion model and its metadata into api/model/."""
    export_dir.mkdir(parents=True, exist_ok=True)
    model = load_champion_model(local_model_path=export_dir / "champion_model.joblib")

    model_path = export_dir / "champion_model.joblib"
    joblib.dump(model, model_path)

    metadata_path = export_dir / "model_metadata.json"
    if not metadata_path.exists():
        metadata = {
            "model_name": type(model).__name__,
            "model_version": "champion",
            "target": TARGET_COLUMN,
            "unit": TARGET_UNIT,
            "features": list(FEATURE_COLUMNS),
            "preprocessing_version": PREPROCESSING_VERSION,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Champion model exported to {model_path}")
    return model_path


if __name__ == "__main__":
    export_champion_model()
