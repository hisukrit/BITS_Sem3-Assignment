# API Testing & Documentation (Sub-objective 2.3)

Base URL (local): `http://127.0.0.1:8000`

Interactive OpenAPI UI: `http://127.0.0.1:8000/docs`

## Start services

```bash
cd /Users/suksarkar/Documents/Sem3-BITS/API
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
```

## Sample requests (curl)

### 1. Health — `GET /health`

**Request**

```bash
curl -s -w "\nHTTP %{http_code}\n" http://127.0.0.1:8000/health
```

**Expected:** HTTP `200`, body `{"status":"ok","service":"credit-default-ml-api"}`

---

### 2. Application details (≥4 fields) — `GET /api/v1/application`

**Request**

```bash
curl -s -w "\nHTTP %{http_code}\n" http://127.0.0.1:8000/api/v1/application | jq
```

**Expected:** HTTP `200`

**Sample response**

```json
{
  "flow_name": "credit-default-ml-pipeline",
  "deployment_name": "credit-default-every-2-min",
  "prefect_api_url": "http://127.0.0.1:4200/api",
  "project_root": "/Users/suksarkar/Documents/Sem3-BITS/API",
  "artifacts_directory": "/Users/suksarkar/Documents/Sem3-BITS/API/artifacts",
  "python_pipeline_modules": ["ingestion", "preprocessing", "eda"]
}
```

---

### 3. Pipeline run log — `GET /api/v1/pipeline/runs`

**Request**

```bash
curl -s -w "\nHTTP %{http_code}\n" "http://127.0.0.1:8000/api/v1/pipeline/runs?limit=5" | jq
```

**Expected:** HTTP `200` after at least one pipeline run.

---

### 4. Prefect flows (built-in orchestration API) — `GET /api/v1/prefect/flows`

Requires Prefect Server or Prefect Cloud:

```bash
prefect server start   # separate terminal
python scripts/deploy_pipeline.py
```

**Request**

```bash
curl -s -w "\nHTTP %{http_code}\n" http://127.0.0.1:8000/api/v1/prefect/flows | jq '.[0]'
```

**Expected:** HTTP `200` with flow objects when Prefect API is reachable; HTTP `503` when server is down.

---

### 5. EDA report — `GET /api/v1/reports/eda`

**Request**

```bash
curl -s -w "\nHTTP %{http_code}\n" http://127.0.0.1:8000/api/v1/reports/eda | jq '.feature_importance_top15'
```

**Expected:** HTTP `200` after pipeline success; HTTP `404` before first run.

## Postman

Import `http://127.0.0.1:8000/openapi.json` or create a collection with the endpoints above. Capture screenshots of:

- Successful `200` responses for `/health`, `/api/v1/application`, `/api/v1/pipeline/runs`
- Prefect UI at `http://127.0.0.1:4200` showing scheduled flow runs
- Streamlit dashboard (`streamlit run dashboard/app.py`)

## Automated tests

```bash
pytest tests/ -v
```