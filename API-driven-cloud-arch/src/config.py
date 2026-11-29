"""Application configuration."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
LOGS_DIR = ARTIFACTS_DIR / "pipeline_logs"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

# UCI: Default of Credit Card Clients (30,000 records)
DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00352/default%20of%20credit%20card%20clients.xls"
)
RAW_DATA_FILE = RAW_DIR / "credit_card_default.xls"

FLOW_NAME = "credit-default-ml-pipeline"
DEPLOYMENT_NAME = "credit-default-every-2-min"

for path in (RAW_DIR, PROCESSED_DIR, ARTIFACTS_DIR, LOGS_DIR, REPORTS_DIR, FIGURES_DIR):
    path.mkdir(parents=True, exist_ok=True)