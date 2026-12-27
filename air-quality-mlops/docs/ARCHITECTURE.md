# MLOps Architecture

## End-to-End Pipeline

1. **Data & Preprocessing (`data/`, `src/air_quality/`):** Raw `AirQualityUCI.csv` is preserved unchanged. Shared preprocessing (`clean_air_quality_data`, `build_feature_preprocessor`) ensures training and inference use identical feature ordering and transformations.
2. **Experiment Tracking & Registry (`training/`, `registry/`):** `training/train_mlflow.py` logs parameters, metrics, evaluation reports, and `sklearn` pipelines to MLflow. `registry/register_model.py` promotes the lowest-RMSE model to `@champion`, and `registry/export_model.py` exports `api/model/champion_model.joblib` for serving.
3. **Prediction Service (`api/app.py`):** FastAPI loads the exported pipeline once at startup and exposes `GET /health` and `POST /predict` with Pydantic validation.
4. **Containerization (`docker/`):** `docker/Dockerfile` packages the API and validates the model artifact during image build; `docker/docker-compose.yml` orchestrates MLflow + FastAPI.
5. **CI/CD (`.github/workflows/ci.yml`, `Jenkinsfile`):** Automated pipelines run `pytest`, validate the model via `ci/validate_model.py`, and build the Docker image on every push/PR.
