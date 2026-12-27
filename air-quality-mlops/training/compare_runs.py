"""Compare MLflow runs for the Air Quality experiment."""

from __future__ import annotations

import os
from pathlib import Path

from mlflow.tracking import MlflowClient

from src.air_quality.evaluation import format_metrics_summary

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_NAME = "air-quality-co-prediction"


def compare_experiment_runs(
    experiment_name: str = EXPERIMENT_NAME,
    tracking_uri: str | None = None,
) -> list[dict[str, object]]:
    """Fetch and rank runs from MLflow by lowest test RMSE."""
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    client = MlflowClient(tracking_uri=uri)

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found at {uri}")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.test_rmse ASC"],
    )
    if not runs:
        raise ValueError(f"No runs found in experiment '{experiment_name}'")

    summary: list[dict[str, object]] = []
    for run in runs:
        summary.append(
            {
                "run_id": run.info.run_id,
                "model_name": run.data.params.get("model_name", run.info.run_name),
                "mae": run.data.metrics.get("test_mae", float("nan")),
                "rmse": run.data.metrics.get("test_rmse", float("nan")),
                "r2": run.data.metrics.get("test_r2", float("nan")),
            }
        )

    print(format_metrics_summary(summary))
    best = summary[0]
    print(f"\nBest run: {best['model_name']} (run_id={best['run_id']}, RMSE={best['rmse']:.4f})")
    return summary


if __name__ == "__main__":
    compare_experiment_runs()
