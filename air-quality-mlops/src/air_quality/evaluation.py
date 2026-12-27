"""Evaluation metrics and comparison reporting for regression models."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def compute_regression_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> dict[str, float]:
    """Compute MAE, RMSE, and R2 for regression predictions."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": float(root_mean_squared_error(y_true_arr, y_pred_arr)),
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
    }


def format_metrics_summary(results: list[dict[str, object]]) -> str:
    """Format a readable comparison table for trained models."""
    header = f"{'Model':<26} {'MAE':>10} {'RMSE':>10} {'R2':>10}"
    separator = "-" * len(header)
    lines = [header, separator]
    for row in results:
        lines.append(
            f"{str(row['model_name']):<26} "
            f"{float(row['mae']):>10.4f} "
            f"{float(row['rmse']):>10.4f} "
            f"{float(row['r2']):>10.4f}"
        )
    return "\n".join(lines)
