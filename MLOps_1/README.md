# Heart Disease MLOps (Tasks 1–6, 8)

Binary classifier for the [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) Cleveland subset, with MLflow tracking, CI/CD, and a Dockerized FastAPI service.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Task 1 — Data

```bash
python scripts/download_data.py
```

Produces:

- `data/raw/processed.cleveland.data`
- `data/processed/heart_clean.csv`

EDA: open `notebooks/01_eda.ipynb`.

## Tasks 2–4 — Train & package

```bash
python -m src.train
```

- Logs **logistic regression** and **random forest** runs to MLflow (default: `./mlflow.db` SQLite store).
- Saves the best full pipeline (preprocessing + model) to `models/heart_pipeline.joblib`.

View experiments:

```bash
mlflow ui --backend-store-uri sqlite:///$(pwd)/mlflow.db
```

**Lab / MLflow 3+:** pull latest `src/train.py` (SQLite store + pickle model logging). Without pull:

```bash
# tracking store
MLFLOW_TRACKING_URI="sqlite:///$(pwd)/mlflow.db" python -m src.train
# skops untrusted numpy.dtype — patch train.py: log_model(..., serialization_format="pickle", name="model")
```

## Task 5 — Tests & CI

```bash
ruff check src api tests scripts
pytest tests/ -v
```

GitHub Actions workflow: `.github/workflows/ci.yml` (lint → pytest → download → train → upload artifacts).

## Task 6 — API & Docker

Local API (requires trained model):

```bash
uvicorn api.main:app --reload --port 8080
```

Sample request:

```bash
curl -s http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "age": 57, "sex": 1, "cp": 2, "trestbps": 140, "chol": 240,
      "fbs": 0, "restecg": 0, "thalach": 150, "exang": 0, "oldpeak": 1.2,
      "slope": 2, "ca": 0, "thal": 3
    }
  }'
```

Docker:

```bash
docker build -t heart-disease-api .
docker run --rm -p 8080:8080 heart-disease-api
```

## Task 8 — Monitoring & logging

Logging:

- Every HTTP request (except `/metrics`) → `heart_api.access` logs: method, path, status, latency.
- `/predict` also logs prediction outcome; invalid input logs `status=422`.

Prometheus metrics at `GET /metrics`:

- `http_requests_total`, `http_request_duration_seconds`, `heart_predictions_total`

Local Prometheus + Grafana (run after `docker build` / trained model in image):

```bash
docker compose -f docker-compose.monitoring.yml up --build
```

| URL | Purpose |
|-----|---------|
| http://localhost:8080/metrics | Prometheus scrape endpoint |
| http://localhost:9090 | Prometheus UI (Targets → API **UP**) |
| http://localhost:3000 | Grafana (`admin` / `admin`) → **Heart Disease API** dashboard |

Sample traffic and screenshot checklist: `screenshots/README.md`.

## Layout

| Path | Role |
|------|------|
| `src/data_processing.py` | Download, clean, split |
| `src/features.py` | Preprocessing + model pipelines |
| `src/train.py` | CV, MLflow, model selection |
| `src/inference.py` | Load & predict |
| `api/main.py` | `/health`, `/predict`, `/metrics` |
| `api/monitoring.py` | Logging middleware + Prometheus metrics |
| `docker-compose.monitoring.yml` | API + Prometheus + Grafana |
| `monitoring/` | Prometheus & Grafana provisioning |
| `tests/` | Pytest unit tests |