# Model Experiments & Evaluation Strategy

## Problem Formulation

Supervised regression to estimate contemporaneous hourly `CO(GT)` (`mg/m^3`) from co-located sensor responses, environmental variables, and calendar/diurnal features.

## Splitting Strategy

Because observations are hourly time-ordered measurements, random splitting would leak adjacent hours across train and test sets. We sort records chronologically by `timestamp` and use an 80% / 20% chronological split (`shuffle=False`).

## Candidate Models

1. **LinearRegression** (Baseline): fast, interpretable linear benchmark.
2. **RandomForestRegressor** (`n_estimators=200`, `max_depth=14`, `min_samples_leaf=2`): non-linear ensemble capturing sensor cross-sensitivities and temperature/humidity interactions.
3. **GradientBoostingRegressor** (`n_estimators=200`, `learning_rate=0.05`, `max_depth=4`): sequential boosting candidate.

## Evaluation Metrics

- **MAE** (Mean Absolute Error, `mg/m^3`)
- **RMSE** (Root Mean Squared Error, `mg/m^3`)
- **R²** (Coefficient of Determination)

## Running & Comparing in MLflow

```bash
python -m training.train_mlflow
python -m training.compare_runs
python -m registry.register_model
python -m registry.export_model
```

Launch the MLflow UI locally to inspect logged parameters, metrics, `evaluation_report.json`, and model artifacts:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
