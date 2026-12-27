"""Reproducible preprocessing and chronological splitting for AirQualityUCI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.air_quality.features import (
    DROPPED_COLUMNS,
    FEATURE_COLUMNS,
    MISSING_VALUE_MARKER,
    TARGET_COLUMN,
    add_time_features,
    parse_timestamp_series,
)

PREPROCESSING_VERSION = "v1.0.0"


@dataclass(frozen=True)
class SplitDataset:
    """Chronological train/test split container."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_timestamps: pd.Series
    test_timestamps: pd.Series


def load_raw_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the raw UCI Air Quality CSV without altering the source file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path, sep=";", decimal=",", low_memory=False)
    # Remove trailing unnamed columns caused by trailing semicolons (;;)
    unnamed_cols = [col for col in df.columns if str(col).startswith("Unnamed")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
    df.columns = [str(col).strip() for col in df.columns]
    # Drop trailing empty rows
    df = df.dropna(how="all").reset_index(drop=True)
    return df


def clean_air_quality_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw AirQualityUCI DataFrame and engineer time features."""
    cleaned = df.copy()

    # Parse timestamp first and drop rows with invalid/missing Date or Time
    cleaned["timestamp"] = parse_timestamp_series(cleaned)
    cleaned = cleaned.dropna(subset=["timestamp"]).copy()

    # Convert numeric columns and replace documented -200 sentinel with NaN
    numeric_cols = [
        col for col in cleaned.columns if col not in {"Date", "Time", "timestamp"}
    ]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        cleaned[col] = cleaned[col].replace(MISSING_VALUE_MARKER, np.nan)

    # Drop columns with excessive missingness (e.g., NMHC(GT) ~90.2% missing)
    cols_to_drop = [col for col in DROPPED_COLUMNS if col in cleaned.columns]
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)

    # Drop duplicate observations and sort chronologically
    cleaned = cleaned.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")

    # Never impute target values: drop rows where target CO(GT) is missing
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).copy()

    # Add time features
    cleaned = add_time_features(cleaned, timestamp_col="timestamp")

    # Drop raw Date/Time string columns now that timestamp & time features exist
    cleaned = cleaned.drop(columns=[c for c in ("Date", "Time") if c in cleaned.columns])
    return cleaned.reset_index(drop=True)


def chronological_train_test_split(
    cleaned_df: pd.DataFrame,
    test_size: float = 0.2,
) -> SplitDataset:
    """Split cleaned data chronologically to prevent temporal data leakage."""
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    ordered = cleaned_df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(ordered) * (1.0 - test_size))
    if split_idx <= 0 or split_idx >= len(ordered):
        raise ValueError("Dataset is too small for the requested split ratio.")

    train_df = ordered.iloc[:split_idx]
    test_df = ordered.iloc[split_idx:]

    feature_list = list(FEATURE_COLUMNS)
    return SplitDataset(
        X_train=train_df[feature_list].copy(),
        X_test=test_df[feature_list].copy(),
        y_train=train_df[TARGET_COLUMN].copy(),
        y_test=test_df[TARGET_COLUMN].copy(),
        train_timestamps=train_df["timestamp"].copy(),
        test_timestamps=test_df["timestamp"].copy(),
    )


def build_feature_preprocessor() -> Pipeline:
    """Create a scikit-learn preprocessing pipeline fitted only on training data."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def prepare_training_data(
    csv_path: str | Path,
    test_size: float = 0.2,
) -> SplitDataset:
    """Load, clean, and chronologically split AirQualityUCI data."""
    raw_df = load_raw_dataset(csv_path)
    cleaned_df = clean_air_quality_data(raw_df)
    return chronological_train_test_split(cleaned_df, test_size=test_size)
