"""Data ingestion from OpenML (UCI Default of Credit Card Clients mirror)."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from sklearn.datasets import fetch_openml

from src.config import DATASET_URL, RAW_DATA_FILE, RAW_DIR

logger = logging.getLogger(__name__)

OPENML_DATA_ID = 42477

UCI_COLUMN_NAMES = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
    "default",
]

# Business context (1.1): predict whether a client will default on credit payment
BUSINESS_PROBLEM = (
    "Credit institutions need to estimate the probability that a cardholder will "
    "default on payment next month. Accurate risk scoring reduces losses and "
    "supports fair lending decisions."
)


def _fetch_from_openml() -> pd.DataFrame:
    logger.info("Fetching OpenML data_id=%s (UCI credit default)", OPENML_DATA_ID)
    bunch = fetch_openml(data_id=OPENML_DATA_ID, as_frame=True, parser="auto")
    features = bunch.data.astype(float)
    target = bunch.target.astype(int)
    features.columns = UCI_COLUMN_NAMES[:-1]
    df = features.join(target.rename("default"))
    csv_path = RAW_DIR / "credit_card_default_openml.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Cached %d rows to %s", len(df), csv_path)
    return df


def _try_uci_download() -> bool:
    """Optional legacy UCI URL; returns True if file saved."""
    try:
        response = requests.get(DATASET_URL, timeout=60)
        if response.status_code != 200:
            return False
        RAW_DATA_FILE.write_bytes(response.content)
        return True
    except requests.RequestException:
        return False


def load_raw_dataframe() -> pd.DataFrame:
    """Load credit default dataset (OpenML primary, UCI XLS fallback)."""
    csv_cache = RAW_DIR / "credit_card_default_openml.csv"
    if csv_cache.exists():
        df = pd.read_csv(csv_cache)
        logger.info("Loaded %d rows from cache", len(df))
        return df

    if RAW_DATA_FILE.exists():
        df = pd.read_excel(RAW_DATA_FILE, header=1)
        df.columns = [str(c).strip() for c in df.columns]
        if "default payment next month" in df.columns:
            df = df.rename(columns={"default payment next month": "default"})
        df = df.dropna(how="all")
        return df

    if _try_uci_download():
        return load_raw_dataframe()

    return _fetch_from_openml()


def ingestion_summary(df: pd.DataFrame) -> dict:
    """Metadata returned for API / logs."""
    return {
        "business_problem": BUSINESS_PROBLEM,
        "source": f"OpenML data_id={OPENML_DATA_ID} (UCI Default of Credit Card Clients)",
        "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
    }