"""Tests for dataset loading, cleaning, feature engineering, and chronological split."""

from __future__ import annotations

from pathlib import Path

from src.air_quality.features import FEATURE_COLUMNS, MISSING_VALUE_MARKER, TARGET_COLUMN
from src.air_quality.preprocessing import (
    chronological_train_test_split,
    clean_air_quality_data,
    load_raw_dataset,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "AirQualityUCI.csv"


def test_raw_dataset_is_readable_and_has_expected_columns() -> None:
    df = load_raw_dataset(DATA_PATH)
    assert len(df) > 9000
    assert "Date" in df.columns
    assert "Time" in df.columns
    assert TARGET_COLUMN in df.columns
    assert not any(str(col).startswith("Unnamed") for col in df.columns)


def test_cleaning_handles_missing_markers_and_drops_target_nans() -> None:
    raw_df = load_raw_dataset(DATA_PATH)
    cleaned_df = clean_air_quality_data(raw_df)

    assert "NMHC(GT)" not in cleaned_df.columns
    assert cleaned_df[TARGET_COLUMN].isna().sum() == 0
    assert (cleaned_df[TARGET_COLUMN] == MISSING_VALUE_MARKER).sum() == 0

    for col in FEATURE_COLUMNS:
        assert col in cleaned_df.columns
        if col in cleaned_df.select_dtypes(include="number").columns:
            assert (cleaned_df[col] == MISSING_VALUE_MARKER).sum() == 0


def test_chronological_split_has_no_target_leakage_or_temporal_overlap() -> None:
    raw_df = load_raw_dataset(DATA_PATH)
    cleaned_df = clean_air_quality_data(raw_df)
    split = chronological_train_test_split(cleaned_df, test_size=0.2)

    assert TARGET_COLUMN not in split.X_train.columns
    assert list(split.X_train.columns) == list(FEATURE_COLUMNS)
    assert list(split.X_test.columns) == list(FEATURE_COLUMNS)
    assert split.train_timestamps.max() < split.test_timestamps.min()
    assert len(split.X_train) > len(split.X_test)
