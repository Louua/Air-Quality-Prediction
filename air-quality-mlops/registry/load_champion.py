"""Load the champion model from MLflow Model Registry or local exported artifact."""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import mlflow.sklearn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_MODEL = PROJECT_ROOT / "api" / "model" / "champion_model.joblib"
REGISTERED_MODEL_NAME = "air-quality-co-predictor"


def load_champion_model(
    local_model_path: Path = DEFAULT_LOCAL_MODEL,
    registered_model_name: str = REGISTERED_MODEL_NAME,
    tracking_uri: str | None = None,
) -> object:
    """Load the champion model from MLflow Registry, falling back to local joblib."""
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    try:
        mlflow.set_tracking_uri(uri)
        return mlflow.sklearn.load_model(f"models:/{registered_model_name}@champion")
    except Exception:
        if local_model_path.exists():
            return joblib.load(local_model_path)
        raise FileNotFoundError(
            f"Could not load champion from MLflow ({uri}) or local path ({local_model_path})."
        )


if __name__ == "__main__":
    model = load_champion_model()
    print(f"Loaded champion model: {type(model).__name__}")
