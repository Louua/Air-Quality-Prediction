# Technical Reflection & Limitations

## Scope Boundaries

- **Contemporaneous Estimation vs. Forecasting:** This system estimates `CO(GT)` from contemporaneous sensor and environmental measurements at the same timestamp. It does not forecast future pollution levels.
- **Geographic & Historical Specificity:** The UCI Air Quality dataset was collected in an Italian urban area between March 2004 and April 2005. It should not be presented as live air-quality measurements in Tunisia or used for certified public-health decisions.

## Data Quality Lessons

- **Sentinel Values (`-200`):** Blindly treating `-200` as a valid measurement or replacing all missing values with `0` severely distorts regression targets and sensor distributions.
- **Sparse Reference Columns:** `NMHC(GT)` is missing in 90.23% of rows and must be dropped rather than heavily imputed.
- **Target Integrity:** Rows missing `CO(GT)` (17.99%) are excluded rather than imputed to avoid training on fabricated ground truth.

## Potential Extensions

- Time-series forecasting using lagged features and walk-forward validation.
- Feature importance and sensor drift monitoring in production.
- Generalization study using local Tunisian environmental monitoring datasets.
