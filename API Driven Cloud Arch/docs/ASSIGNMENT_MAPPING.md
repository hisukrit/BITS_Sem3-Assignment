# BITS Assignment Rubric Mapping

| Requirement | Implementation |
|-------------|----------------|
| **1.1 Business understanding** | Credit card default risk — `src/data/ingestion.py` (`BUSINESS_PROBLEM`) |
| **1.2 Data ingestion** | UCI *Default of Credit Card Clients* (~30,000 rows) — automatic download |
| **1.3 Pre-processing** | `src/data/preprocessing.py` — stats, dtypes, missing, median imputation, MinMax normalization |
| **1.4 EDA** | `src/data/eda.py` — correlation, binning, one-hot encoding, RF feature importance, uni/bi plots |
| **1.5 DataOps** | Prefect flow `src/pipeline/flow.py`, 2-min schedule via `scripts/deploy_pipeline.py`, logs + Streamlit dashboard |
| **3.1 Retrieve via APIs** | FastAPI proxies Prefect REST (`/api/v1/prefect/`*) + local reports |
| **3.2 Four+ details** | `GET /api/v1/application` returns flow, deployment, API URL, paths, modules |
| **3.3 Test & document** | `docs/API.md`, `tests/test_api.py`, OpenAPI at `/docs` |

## Cloud dashboard

1. **Prefect Cloud** (recommended): sign up at https://app.prefect.cloud, set `PREFECT_API_URL` and API key, deploy the flow — runs appear on the Prefect dashboard.
2. **Prefect Server (local)**: `prefect server start` → http://127.0.0.1:4200
3. **Streamlit mirror**: `streamlit run dashboard/app.py` — shows `artifacts/pipeline_logs/run_history.jsonl`