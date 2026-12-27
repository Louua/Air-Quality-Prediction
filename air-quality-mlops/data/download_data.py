"""Download the official UCI Air Quality dataset reproducibly."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

UCI_ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
TARGET_DIR = Path(__file__).resolve().parent


def download_air_quality_dataset(output_dir: Path = TARGET_DIR) -> Path:
    """Download and extract AirQualityUCI.csv from the official UCI archive."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "AirQualityUCI.csv"

    with urllib.request.urlopen(UCI_ARCHIVE_URL, timeout=60) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        zf.extract("AirQualityUCI.csv", path=output_dir)

    return csv_path


if __name__ == "__main__":
    path = download_air_quality_dataset()
    print(f"Downloaded dataset to: {path}")
