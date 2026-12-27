# Dataset Documentation — UCI Air Quality (`AirQualityUCI.csv`)

## Source

- **Dataset:** UCI Machine Learning Repository — Air Quality (ID 360)
- **URL:** https://archive.ics.uci.edu/dataset/360/air+quality
- **Period:** `10/03/2004 18.00.00` to `04/04/2005 14.00.00`
- **Raw observations:** 9,357 non-empty hourly records (plus trailing empty `;` rows and two trailing empty columns).
- **Formatting:** Semicolon (`;`) delimiter, comma (`,`) decimal separator, missing values encoded as `-200`.

## Observed Missingness (`-200` Sentinel)

| Column | Missing Count | Missing % | Handling Strategy |
| :--- | ---: | ---: | :--- |
| `CO(GT)` *(Target)* | 1,683 | 17.99% | Drop rows where target is missing (never impute target) |
| `PT08.S1(CO)` | 366 | 3.91% | Median imputation fitted on train split only |
| `NMHC(GT)` | 8,443 | 90.23% | **Dropped** (>90% missing) |
| `C6H6(GT)` | 366 | 3.91% | Median imputation fitted on train split only |
| `PT08.S2(NMHC)` | 366 | 3.91% | Median imputation fitted on train split only |
| `NOx(GT)` | 1,639 | 17.52% | Median imputation fitted on train split only |
| `PT08.S3(NOx)` | 366 | 3.91% | Median imputation fitted on train split only |
| `NO2(GT)` | 1,642 | 17.55% | Median imputation fitted on train split only |
| `PT08.S4(NO2)` | 366 | 3.91% | Median imputation fitted on train split only |
| `PT08.S5(O3)` | 366 | 3.91% | Median imputation fitted on train split only |
| `T` (°C) | 366 | 3.91% | Median imputation fitted on train split only |
| `RH` (%) | 366 | 3.91% | Median imputation fitted on train split only |
| `AH` | 366 | 3.91% | Median imputation fitted on train split only |

## Target and Feature Definition

- **Target:** `CO(GT)` — True hourly averaged Carbon Monoxide concentration in `mg/m^3`.
- **Contemporaneous Features (11):** `PT08.S1(CO)`, `C6H6(GT)`, `PT08.S2(NMHC)`, `NOx(GT)`, `PT08.S3(NOx)`, `NO2(GT)`, `PT08.S4(NO2)`, `PT08.S5(O3)`, `T`, `RH`, `AH`.
- **Engineered Time Features (4):** `hour`, `day_of_week`, `month`, `is_weekend` extracted from `Date` (`DD/MM/YYYY`) and `Time` (`HH.MM.SS`), capturing urban diurnal and weekly traffic cycles.
- **Leakage Prevention:** `CO(GT)` is strictly excluded from input features; `SimpleImputer(strategy="median")` and `StandardScaler()` are fitted exclusively on the chronological training split.
