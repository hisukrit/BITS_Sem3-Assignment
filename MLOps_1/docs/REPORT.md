# Heart Disease MLOps — Technical Report

**Name:** Sukrit Sarkar  
**BITS ID:** 2025AB05235  
**Course:** MLOps — Semester 3  
**Date:** December 2026  
**Repository:** https://github.com/hisukrit/heart-disease-mlops  

---

## Abstract

This report documents an end-to-end machine learning operations (MLOps) project that predicts the presence of heart disease using the UCI Cleveland heart disease dataset. The work spans data ingestion and cleaning, exploratory analysis, training of scikit-learn pipelines with MLflow experiment tracking, automated testing and continuous integration via GitHub Actions, deployment of a FastAPI inference service in Docker and Kubernetes, and operational monitoring with structured logging, Prometheus metrics, and Grafana dashboards. The selected production artifact is a persisted scikit-learn pipeline (preprocessing plus logistic regression classifier) with cross-validated ROC-AUC of approximately 0.90. All source code, workflows, and deployment manifests are publicly available in the linked GitHub repository.

---

## 1. Introduction

Cardiovascular disease remains a leading cause of mortality worldwide. Early risk stratification from routine clinical measurements can support preventive care. This project implements a **binary classifier** that estimates whether a patient is likely to have heart disease based on demographic and clinical features from the well-known **Cleveland subset** of the UCI Heart Disease dataset.

The assignment requirements map to a modern MLOps lifecycle rather than a standalone notebook exercise. Specific objectives include:

1. **Reproducible data pipeline** — scripted download, cleaning, and versioning of processed data.
2. **Model development** — comparable algorithms with cross-validation and hold-out evaluation.
3. **Experiment tracking** — MLflow for parameters, metrics, plots, and model artifacts.
4. **Quality gates** — unit tests and linting enforced in CI.
5. **Serving** — REST API for `/health` and `/predict`.
6. **Deployment** — container image and optional Kubernetes manifests.
7. **Observability** — request logging and Prometheus/Grafana monitoring.

The repository is structured as a small but realistic monolith suitable for academic demonstration and extension toward production patterns (model registry, separate training/serving jobs, etc.).

---

## 2. Environment and Project Setup

### 2.1 Technology stack

| Layer | Technology | Version (pinned) |
|--------|------------|------------------|
| Language | Python | 3.11 (CI); 3.9+ locally |
| Data | pandas, numpy | 2.2.3 / 1.26.4 |
| ML | scikit-learn | 1.5.2 |
| Tracking | MLflow | 2.18.0 |
| API | FastAPI, uvicorn | 0.115.6 / 0.32.1 |
| Metrics | prometheus-client | 0.21.1 |
| Quality | pytest, ruff | 8.3.4 / 0.8.4 |
| Containers | Docker, Docker Compose | — |
| Orchestration | Kubernetes (local) | Minikube / kind / Docker Desktop |

### 2.2 Repository layout

The public repository `heart-disease-mlops` organizes code by concern:

| Path | Purpose |
|------|---------|
| `scripts/download_data.py` | CLI entry to fetch and clean data |
| `src/data_processing.py` | Load, impute, target derivation, train/test split |
| `src/constants.py` | Feature names, URLs, column groups |
| `src/features.py` | `ColumnTransformer` + logistic regression / random forest pipelines |
| `src/train.py` | Cross-validation, MLflow logging, model selection, `joblib` export |
| `src/inference.py` | Load pipeline and run prediction helpers |
| `api/main.py` | FastAPI application |
| `api/monitoring.py` | Logging middleware, Prometheus counters/histograms |
| `tests/` | Pytest suites for data, models, API, metrics |
| `notebooks/01_eda.ipynb` | Exploratory data analysis |
| `.github/workflows/ci.yml` | Continuous integration pipeline |
| `Dockerfile` | API container image |
| `docker-compose.monitoring.yml` | API + Prometheus + Grafana stack |
| `monitoring/` | Prometheus scrape config and Grafana provisioning |
| `k8s/` | Kubernetes Deployment, Service, Ingress (local deployment) |

### 2.3 Local setup procedure

Developers create a virtual environment, install dependencies, and optionally train before serving:

```bash
git clone https://github.com/hisukrit/heart-disease-mlops.git
cd heart-disease-mlops
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python -m src.train
```

The trained pipeline is written to `models/heart_pipeline.joblib`. Metadata describing the model selection decision is stored in `models/model_metadata.json`.

**Note on environments:** Training and Docker Compose monitoring were demonstrated on a Linux lab virtual machine. Kubernetes deployment is intended for a separate machine with a local cluster (Minikube, kind, or Docker Desktop Kubernetes), as shared notebook servers typically do not provide cluster admin access.

---

## 3. Data Acquisition and Preprocessing

### 3.1 Data source

The Cleveland processed heart disease file is retrieved from the UCI Machine Learning Repository URL configured in `src/constants.py`:

`https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data`

The raw file uses comma-separated values with `?` denoting missing entries. After download, the raw copy is stored under `data/raw/processed.cleveland.data`; the cleaned CSV is written to `data/processed/heart_clean.csv`.

### 3.2 Features and target

Thirteen input features are used for modeling:

- **Demographic / clinical:** `age`, `sex`, `cp` (chest pain type), `trestbps` (resting blood pressure), `chol` (serum cholesterol), `fbs` (fasting blood sugar > 120 mg/dl), `restecg` (resting ECG results), `thalach` (maximum heart rate achieved), `exang` (exercise induced angina), `oldpeak` (ST depression), `slope` (slope of peak exercise ST segment), `ca` (number of major vessels colored by fluoroscopy), `thal` (thalassemia).

The original Cleveland label column `num` indicates disease severity (0–4). For binary classification, the cleaning step defines:

- **Target = 0** when `num == 0` (no disease)
- **Target = 1** when `num > 0` (disease present)

This definition matches common practice for the Cleveland subset and is implemented in `clean_heart_data()`.

### 3.3 Missing value handling

Missing values are imputed column-wise before modeling:

- **Categorical columns** (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`): mode imputation.
- **Numeric columns** (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`): median imputation.

All feature columns are cast to float for downstream sklearn compatibility; the target remains integer `{0, 1}`.

### 3.4 Train/test split

`train_test_split_data()` performs a **stratified** 80/20 split with `random_state=42`, preserving class proportions in both partitions. This split is used for hold-out evaluation after cross-validation on the training fold.

---

## 4. Exploratory Data Analysis

Exploratory analysis is captured in `notebooks/01_eda.ipynb`. The notebook loads the same cleaned dataset produced by `build_clean_dataset()` to ensure consistency with the training pipeline.

### 4.1 Dataset scale

The Cleveland subset contains **303 patient records** after loading and cleaning. This small sample size implies that performance estimates have non-trivial variance; cross-validation is therefore preferred over a single train/test split for model comparison.

### 4.2 Class balance

The notebook plots `TARGET_COLUMN` value counts (bar chart: “No disease” vs “Disease”). The Cleveland subset is **moderately imbalanced**—the disease-positive class is slightly more frequent than the negative class. This motivates use of **balanced class weights** in both candidate classifiers so that the learning algorithm does not under-weight the minority class during training.

### 4.3 Univariate and correlation structure

Histograms summarize distributions of numeric features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`). A correlation heatmap over all numeric-encoded features plus the target highlights relationships useful for interpretation. Clinically, lower maximum heart rate (`thalach`), higher ST depression (`oldpeak`), and exercise angina (`exang`) often correlate with positive disease status; the exact coefficients are left to the trained model and MLflow artifacts rather than over-interpreted in EDA alone.

### 4.4 EDA conclusions feeding modeling

1. Use **stratified** splitting and **balanced** class weights.
2. Treat categorical variables explicitly (one-hot encoding in the pipeline).
3. Compare at least two model families (linear vs tree ensemble) under identical preprocessing.
4. Select models primarily on **ROC-AUC** given possible class imbalance and the need for ranking/threshold tuning.

*Figures for the submitted PDF:* export the class balance bar chart, one numeric histogram grid, and the correlation heatmap from the notebook.

---

## 5. Model Development

### 5.1 Preprocessing and pipeline design

All models share a single sklearn `Pipeline` structure defined in `src/features.py`:

1. **Preprocessor (`ColumnTransformer`)**
   - Numeric branch: `SimpleImputer(strategy="median")` → `StandardScaler()`.
   - Categorical branch: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

2. **Classifier** — either `LogisticRegression` or `RandomForestClassifier`.

This design ensures that preprocessing is **fit only on training data** within each cross-validation fold and on the final training set for hold-out evaluation, avoiding leakage.

### 5.2 Candidate algorithms

| Model | Key hyperparameters | Rationale |
|--------|---------------------|-----------|
| **Logistic regression** | `max_iter=1000`, `class_weight="balanced"`, `random_state=42` | Interpretable linear baseline; strong on small tabular data |
| **Random forest** | `n_estimators=200`, `max_depth=8`, `min_samples_leaf=2`, `class_weight="balanced"` | Captures non-linear interactions; robust baseline |

### 5.3 Cross-validation and metrics

`src/train.py` evaluates each candidate with **stratified k-fold cross-validation** on the training portion:

- **k = 5** folds in local training
- **k = 3** folds when environment variable `CI=true` (faster CI runs)

Scoring metrics per fold: accuracy, precision, recall, and **ROC-AUC**. Mean and standard deviation across folds are logged to MLflow.

After CV, the pipeline is refit on the full training set and evaluated on the **hold-out test set** (20%). Hold-out metrics logged: `holdout_accuracy`, `holdout_precision`, `holdout_recall`, `holdout_roc_auc`. A **ROC curve plot** is saved as an MLflow artifact under `plots/`.

### 5.4 Model selection results

Selection criterion: maximize **mean CV ROC-AUC**. Results recorded in `models/model_metadata.json`:

| Candidate | CV ROC-AUC (mean) |
|-----------|-------------------|
| **logistic_regression** | **0.9025** (selected) |
| random_forest | 0.9015 |

The logistic regression pipeline wins by a small margin on this dataset and seed. The winning estimator is serialized with **joblib** to `models/heart_pipeline.joblib` and bundled into the Docker image for serving.

### 5.5 Inference interface

`src/inference.py` loads the joblib pipeline (path from `MODEL_PATH` environment variable or default). The `predict()` function accepts a dictionary of feature names to values, returns prediction label, confidence, and positive-class probability for API responses.

---

## 6. MLflow Experiment Tracking

### 6.1 Experiment organization

- **Experiment name:** `heart-disease-classification`
- **One MLflow run per candidate model** (`logistic_regression`, `random_forest`)

### 6.2 Logged content per run

| Category | Items |
|----------|--------|
| Parameters | `cv_folds`, `random_state` |
| Tags | `model_type` |
| Metrics | `cv_*_mean/std` for accuracy, precision, recall, roc_auc; holdout_* |
| Artifacts | ROC curve PNG; sklearn model (pickle serialization for MLflow 3 compatibility via `_log_sklearn_model`) |

### 6.3 Tracking backends

- **Local development:** file store under `./mlruns` with `MLFLOW_ALLOW_FILE_STORE=true` for MLflow 3.x compatibility.
- **CI:** SQLite database `mlflow.db` at repository root via `MLFLOW_TRACKING_URI` in GitHub Actions.

Viewing runs locally:

```bash
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --host 127.0.0.1 --port 5000 --backend-store-uri ./mlruns
```

### 6.4 MLflow summary for the report

The tracking server provides an audit trail linking each experiment to measurable quality. Reviewers can compare CV and hold-out metrics side by side, inspect ROC curves, and download the logged model artifact for reproducibility. For submission, include screenshots of the MLflow runs table and an expanded run showing metrics and the ROC artifact.

---

## 7. System Architecture

The following architecture summarizes data flow from ingestion through monitoring.

```mermaid
flowchart TB
  subgraph data_plane [Data and training]
    UCI[UCI Cleveland raw file]
    DL[download_data / build_clean_dataset]
    CSV[heart_clean.csv]
    TR[src.train]
    MLF[MLflow tracking]
    ART[heart_pipeline.joblib]
    UCI --> DL --> CSV --> TR
    TR --> MLF
    TR --> ART
  end

  subgraph cicd_plane [CI/CD]
    GH[GitHub push/PR]
    CI[GitHub Actions CI]
    GH --> CI
    CI --> Lint[Ruff]
    CI --> Test[Pytest]
    CI --> TrainCI[Download + train]
    TrainCI --> MLF
  end

  subgraph serve_plane [Serving]
    IMG[Docker image heart-disease-api]
    API[FastAPI uvicorn :8080]
    K8s[Kubernetes Deployment / Service]
    ART --> IMG --> API
    IMG --> K8s
  end

  subgraph obs_plane [Observability]
    LOG[Structured logs heart_api.access]
    MET["/metrics Prometheus"]
    PROM[Prometheus :9090]
    GRAF[Grafana :3000]
    API --> LOG
    API --> MET --> PROM --> GRAF
  end
```

**Request path at inference time:** Client HTTP → FastAPI middleware (logging + metrics) → `predict()` → sklearn pipeline → JSON response with `prediction`, `confidence`, `risk_probability`.

---

## 8. Testing and Continuous Integration

### 8.1 Automated tests

The test suite (`tests/`) includes **11 test functions** across three modules:

| Module | Coverage |
|--------|----------|
| `test_data_processing.py` | Binary target derivation, missing `?` handling, real file integration |
| `test_model.py` | Pipeline fit/predict, inference API shape, optional saved-model test |
| `test_monitoring.py` | `/metrics` exposition, prediction counter increments |

Tests use small synthetic frames or skip when the trained model file is absent, keeping CI deterministic after the training step.

### 8.2 Linting

`ruff check src api tests scripts` enforces style and import hygiene (rules E, F, I, W; line length 100 per `pyproject.toml`).

### 8.3 GitHub Actions workflow

File: `.github/workflows/ci.yml`

**Triggers:** push to `main`/`master`, pull requests.

**Job `build-test-train` (ubuntu-latest, Python 3.11):**

1. Checkout repository
2. Install `requirements.txt` (pip cache enabled)
3. Ruff lint
4. Pytest with short tracebacks
5. Download data and run `python -m src.train` with `CI=true` and SQLite MLflow URI
6. Upload artifact `ml-pipeline-artifacts` (`models/`, `mlflow.db`, `mlruns/`, processed CSV)

Successful runs are visible at:  
https://github.com/hisukrit/heart-disease-mlops/actions  

Example completed workflows include “verify pipelines”, “Update heart_api.json”, and “deployment: monitoring and compose updates” with green status.

*Screenshot for submission:* GitHub Actions run summary showing all steps passed.

---

## 9. Deployment

### 9.1 FastAPI service

The API (`api/main.py`) exposes:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Liveness: `{"status":"ok"}` |
| `/schema` | GET | List of required feature names |
| `/predict` | POST | JSON body `{"features":{...}}` → prediction response |
| `/metrics` | GET | Prometheus text format |

The application loads the model once at startup via FastAPI lifespan and returns HTTP 503 if the model is unavailable.

**Sample predict request:**

```bash
curl -s -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"features":{"age":57,"sex":1,"cp":2,"trestbps":140,"chol":240,
       "fbs":0,"restecg":0,"thalach":150,"exang":0,"oldpeak":1.2,
       "slope":2,"ca":0,"thal":3}}'
```

### 9.2 Docker

The `Dockerfile` uses `python:3.11-slim`, installs requirements, copies `src/`, `api/`, and the trained model files, and starts uvicorn on port 8080.

```bash
docker build -t heart-disease-api:latest .
docker run --rm -p 8080:8080 heart-disease-api:latest
```

On environments where port 8080 is occupied, map an alternate host port (e.g. `-p 8082:8080`).

*Screenshots:* successful `docker build`, `curl /health`, and sample `/predict` JSON response.

### 9.3 Kubernetes (local)

Manifests under `k8s/`:

- **`deployment.yaml`** — single-replica Deployment, image `heart-disease-api:latest`, readiness/liveness probes on `/health`, resource requests/limits.
- **`service.yaml`** — `NodePort` service exposing port 8080 (nodePort 30080).
- **`ingress.yaml`** — optional Ingress host `heart-disease.local` (requires ingress controller).

Deployment procedure (see `k8s/README.md`):

```bash
docker build -t heart-disease-api:latest .
minikube image load heart-disease-api:latest   # if using Minikube
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl get pods,svc
kubectl port-forward svc/heart-disease-api 8080:8080
```

*Screenshots:* `kubectl get pods,svc` with Running pod and working curl against forwarded port.

---

## 10. Monitoring and Logging

### 10.1 Structured logging

Two loggers support operations:

1. **`heart_api.access`** (`RequestLoggingMiddleware`) — logs every HTTP request except `/metrics`: method, route template, status code, latency in milliseconds.
2. **`heart_api`** — on `/predict`, logs outcome (`prediction`, `confidence`) or validation failures (`status=422`).

View logs from the Compose stack:

```bash
docker compose -f docker-compose.monitoring.yml logs --tail=50 api
```

### 10.2 Prometheus metrics

`prometheus-client` instruments:

| Metric | Type | Labels |
|--------|------|--------|
| `http_requests_total` | Counter | method, endpoint, status |
| `http_request_duration_seconds` | Histogram | method, endpoint |
| `heart_predictions_total` | Counter | prediction |

Prometheus configuration (`monitoring/prometheus.yml`) scrapes `http://api:8080/metrics` every 15 seconds on the internal Docker network.

### 10.3 Grafana

`docker-compose.monitoring.yml` launches Grafana on port **3000** (default credentials `admin` / `admin`). Dashboard **Heart Disease API** is provisioned from `monitoring/grafana/provisioning/dashboards/json/heart_api.json`, with datasource Prometheus at `http://prometheus:9090`.

Panels include total HTTP requests by endpoint, prediction counts by class, HTTP 4xx/5xx totals, and request latency (p95). Cumulative counter queries are used so that load-test bursts remain visible after traffic stops.

### 10.4 Verification and load generation

`scripts/verify_monitoring.sh` compares metrics on the host API port with metrics scraped inside the Prometheus container, and confirms Grafana can reach Prometheus.

Recommended traffic loop before screenshots:

```bash
for i in $(seq 1 30); do
  curl -s -o /dev/null http://localhost:8082/health
  curl -s -o /dev/null -X POST http://localhost:8082/predict \
    -H "Content-Type: application/json" \
    -d '{"features":{"age":57,"sex":1,"cp":2,"trestbps":140,"chol":240,
         "fbs":0,"restecg":0,"thalach":150,"exang":0,"oldpeak":1.2,
         "slope":2,"ca":0,"thal":3}}'
done
```

*Screenshots for submission:*

1. Prometheus **Targets** page — job `heart-disease-api`, state **UP**
2. Grafana dashboard **Heart Disease API** with non-zero panels
3. Terminal showing `docker compose logs api` with access and predict lines

---

## 11. Challenges and Lessons Learned

1. **GitHub monorepo vs standalone repo:** Workflows must live at the repository root; nesting under `MLOps_1/` prevents Actions from running in a multi-project assignment repository.
2. **Large binary commits:** CLI installers (e.g. Minikube) must not be committed; GitHub enforces a 100 MB file limit.
3. **Grafana query semantics:** `rate()` panels appear empty after a short burst because counters are flat; cumulative or range-based queries improve demonstrability.
4. **Port conflicts:** A single host port cannot be shared by host-level uvicorn and Docker-published API; stop extra processes or remap ports.
5. **MLflow on CI:** SQLite tracking URI and reduced CV folds balance fidelity with workflow duration (~1 minute train jobs).

---

## 12. Conclusion

This project implements a complete MLOps reference flow for tabular heart disease classification: reproducible data preparation, validated modeling with MLflow traceability, gated releases through GitHub Actions, containerized inference, optional Kubernetes deployment, and production-style observability. The selected logistic regression pipeline achieves strong cross-validated ROC-AUC on the Cleveland subset and is served consistently through FastAPI and Docker.

Future improvements could include a remote MLflow tracking server, DVC for data versioning, separate training and serving images, Helm charts, horizontal pod autoscaling based on request latency, and drift detection on input feature distributions.

**Source code and documentation:**  
https://github.com/hisukrit/heart-disease-mlops  

---

## References

1. UCI Machine Learning Repository — Heart Disease Dataset.  
   https://archive.ics.uci.edu/dataset/45/heart+disease  
2. MLflow Documentation — https://mlflow.org/docs/latest/  
3. FastAPI Documentation — https://fastapi.tiangolo.com/  
4. Prometheus — https://prometheus.io/docs/  
5. Grafana — https://grafana.com/docs/  

---

## Appendix A — Screenshot index for PDF assembly

| Figure | Description |
|--------|-------------|
| Fig. 1 | EDA class balance / correlation (from notebook) |
| Fig. 2 | MLflow experiment runs and ROC artifact |
| Fig. 3 | GitHub Actions green CI run |
| Fig. 4 | Docker `curl /health` and `/predict` |
| Fig. 5 | `kubectl get pods,svc` |
| Fig. 6 | Prometheus targets UP |
| Fig. 7 | Grafana Heart Disease API dashboard |
| Fig. 8 | API access logs (`docker compose logs api`) |

## Appendix B — Model metadata (committed artifact)

```json
{
  "selected_model": "logistic_regression",
  "cv_roc_auc_mean": 0.9024779568257829,
  "candidates": [
    {"model": "logistic_regression", "cv_roc_auc_mean": 0.9024779568257829},
    {"model": "random_forest", "cv_roc_auc_mean": 0.9015455558933819}
  ]
}
```

---

*End of report.*