# Air Quality Dataset (UCI Machine Learning Repository)

- **Source:** [UCI Machine Learning Repository — Air Quality (ID 360)](https://archive.ics.uci.edu/dataset/360/air+quality)
- **Direct archive:** https://archive.ics.uci.edu/static/public/360/air+quality.zip
- **Original file:** `AirQualityUCI.csv` (9,357 hourly observations from March 2004 to April 2005, Italian urban monitoring station).
- **Format:** Semicolon (`;`) separated, comma (`,`) decimal separator, two trailing empty columns, trailing empty rows, missing values encoded as `-200`.

## Reproducible Download

To re-download an unchanged copy of the official archive into `data/`:

```bash
python data/download_data.py
```

`data/AirQualityUCI.csv` must remain unmodified; all cleaning and transformations are performed programmatically in `src/air_quality/preprocessing.py`.
