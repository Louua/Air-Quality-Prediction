"""Feature definitions and time-feature extraction for AirQualityUCI."""

from __future__ import annotations

import pandas as pd

TARGET_COLUMN = "CO(GT)"
TARGET_UNIT = "mg/m^3"
MISSING_VALUE_MARKER = -200.0

# NMHC(GT) is dropped because ~90.23% of its values are missing (-200).
DROPPED_COLUMNS: tuple[str, ...] = ("NMHC(GT)",)

# Contemporaneous sensor and environmental measurements available at inference time.
SENSOR_ENV_COLUMNS: tuple[str, ...] = (
    "PT08.S1(CO)",
    "C6H6(GT)",
    "PT08.S2(NMHC)",
    "NOx(GT)",
    "PT08.S3(NOx)",
    "NO2(GT)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
)

# Calendar/diurnal features derived from Date and Time.
TIME_FEATURE_COLUMNS: tuple[str, ...] = (
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
)

FEATURE_COLUMNS: tuple[str, ...] = SENSOR_ENV_COLUMNS + TIME_FEATURE_COLUMNS


def parse_timestamp_series(df: pd.DataFrame) -> pd.Series:
    """Parse Date (DD/MM/YYYY) and Time (HH.MM.SS) columns into timestamps."""
    datetime_str = df["Date"].astype(str).str.strip() + " " + df["Time"].astype(str).str.strip()
    return pd.to_datetime(datetime_str, format="%d/%m/%Y %H.%M.%S", errors="coerce")


def add_time_features(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """Add justified diurnal and calendar features from a parsed timestamp column."""
    result = df.copy()
    ts = result[timestamp_col]
    result["hour"] = ts.dt.hour.astype("int64")
    result["day_of_week"] = ts.dt.dayofweek.astype("int64")
    result["month"] = ts.dt.month.astype("int64")
    result["is_weekend"] = (ts.dt.dayofweek >= 5).astype("int64")
    return result
