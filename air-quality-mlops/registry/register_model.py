"""Register the best MLflow run in the MLflow Model Registry as 'champion'."""

from __future__ import annotations

import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_NAME = "air-quality-co-prediction"
REGISTERED_MODEL_NAME = "air-quality-co-predictor"


def register_best_model(
    experiment_name: str = EXPERIMENT_NAME,
    registered_model_name: str = REGISTERED_MODEL_NAME,
    tracking_uri: str | None = None,
) -> tuple[str, str]:
    """Select the lowest-RMSE run, register it, and assign the 'champion' alias."""
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found at {uri}")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.test_rmse ASC"],
        max_results=1,
    )
    if not runs:
        raise ValueError(f"No runs found in experiment '{experiment_name}'")

    best_run = runs[0]
    model_uri = f"runs:/{best_run.info.run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=registered_model_name)

    client.set_registered_model_alias(
        name=registered_model_name,
        alias="champion",
        version=mv.version,
    )
    print(
        f"Registered {registered_model_name} v{mv.version} "
        f"(run_id={best_run.info.run_id}) with alias '@champion'."
    )
    return registered_model_name, str(mv.version)


if __name__ == "__main__":
    register_best_model()
