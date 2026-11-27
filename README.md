# Cloud Data Science / ML — Credit Default Pipeline

End-to-end data pipeline and REST API for the BITS **API & Data Pipeline** assignment.

## Business problem (1.1)

Predict **credit card payment default** next month using the UCI *Default of Credit Card Clients* dataset (30,000 clients, 24 features).

## Architecture

```text
UCI dataset → Ingestion → Preprocessing → EDA → artifacts/
                      ↘ Prefect (every 2 min) → Cloud/Server UI
                      ↘ Run logs → Streamlit dashboard
FastAPI → application / report / Prefect metadata APIs
```

## Quick start

```bash
cd /Users/suksarkar/Documents/Sem3-BITS/API
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.

# One-off pipeline run
python -m src.pipeline.flow

# API (Sub-objective 2)
uvicorn api.main:app --reload --port 8000

# Local monitoring dashboard
streamlit run dashboard/app.py

# DataOps schedule (1.5) — Prefect
prefect server start          # terminal 1 — UI http://127.0.0.1:4200
python scripts/deploy_pipeline.py
prefect worker start -p default   # terminal 2
```

### Prefect Cloud

1. Create a free workspace at [Prefect Cloud](https://app.prefect.cloud).
2. `prefect cloud login`
3. Run `python scripts/deploy_pipeline.py` — view runs on the cloud dashboard.

### Fallback scheduler (no Prefect worker)

```bash
python scripts/run_local_scheduler.py
```

## Project layout

| Path | Purpose |
|------|---------|
| `src/data/ingestion.py` | Download & load UCI data |
| `src/data/preprocessing.py` | Cleaning, imputation, normalization |
| `src/data/eda.py` | Correlations, importance, plots |
| `src/pipeline/flow.py` | Prefect orchestration |
| `api/main.py` | FastAPI endpoints |
| `dashboard/app.py` | Run log dashboard |
| `docs/API.md` | Sample requests for Postman/curl |
| `artifacts/` | Reports, figures, logs (generated) |

## Tests

```bash
pytest tests/ -v
```

## Assignment checklist

See [docs/ASSIGNMENT_MAPPING.md](docs/ASSIGNMENT_MAPPING.md).