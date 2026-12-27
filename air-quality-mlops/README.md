# Air Quality Prediction — End-to-End MLOps Pipeline

Engineering MLOps project (*École Polytechnique de Sousse, 2026–2027*) estimating hourly Carbon Monoxide concentration (`CO(GT)` in `mg/m^3`) from sensor and environmental measurements using the **UCI Air Quality Dataset**.

## Repository Structure

```text
air-quality-mlops/
├── data/
│   ├── README.md
│   ├── download_data.py
│   └── AirQualityUCI.csv
├── notebooks/
│   └── air_quality_model.ipynb
├── src/
│   └── air_quality/
│       ├── __init__.py
│       ├── preprocessing.py
│       ├── features.py
│       └── evaluation.py
├── training/
│   ├── train_mlflow.py
│   ├── train_autolog.py
│   └── compare_runs.py
├── registry/
│   ├── register_model.py
│   ├── load_champion.py
│   └── export_model.py
├── api/
│   ├── app.py
│   └── model/
├── tests/
│   ├── test_preprocessing.py
│   ├── test_model.py
│   ├── test_api.py
│   └── test_ci.py
├── ci/
│   └── validate_model.py
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── .github/workflows/ci.yml
├── Jenkinsfile
├── requirements.txt
├── requirements-dev.txt
└── docs/
    ├── DATASET.md
    ├── MODEL_EXPERIMENTS.md
    ├── ARCHITECTURE.md
    └── REFLEXION.md
```

## Quickstart

### 1. Environment Setup

```bash
cd air-quality-mlops
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

### 2. Train & Track Experiments with MLflow

```bash
python -m training.train_mlflow
python -m training.compare_runs
python -m registry.register_model
python -m registry.export_model
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 3. Run Automated Tests

```bash
pytest -v
```

### 4. Run the FastAPI Service

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Sample prediction (using the first observation from `data/AirQualityUCI.csv`, `10/03/2004 18.00.00`):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "PT08.S1(CO)": 1360.0,
    "C6H6(GT)": 11.9,
    "PT08.S2(NMHC)": 1046.0,
    "NOx(GT)": 166.0,
    "PT08.S3(NOx)": 1056.0,
    "NO2(GT)": 113.0,
    "PT08.S4(NO2)": 1692.0,
    "PT08.S5(O3)": 1268.0,
    "T": 13.6,
    "RH": 48.9,
    "AH": 0.7578,
    "hour": 18,
    "day_of_week": 2,
    "month": 3,
    "is_weekend": 0
  }'
```

### 5. Build & Run with Docker

```bash
docker build -f docker/Dockerfile -t air-quality-api:latest .
docker run -p 8000:8000 air-quality-api:latest
```

Or start both MLflow and the API with Docker Compose:

```bash
docker compose -f docker/docker-compose.yml up --build
```

## CI/CD

- **GitHub Actions (`.github/workflows/ci.yml`):** Runs `pytest -v`, validates/trains the model via `ci/validate_model.py`, and builds the Docker image on push and pull requests.
- **Jenkins (`Jenkinsfile`):** Executes checkout, dependency installation, `pytest -v`, model validation, and Docker image build automatically on GitHub push (`githubPush()`).

## Git Collaboration Convention

- Integration branch: `develop`
- Feature branches: `projet-modele`, `projet-mlflow`, `projet-api`, `projet-docker`, `projet-cicd`
- Commit convention: `Projet : <description de la modification>`
