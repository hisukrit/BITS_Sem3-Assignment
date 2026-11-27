"""Data preprocessing: stats, missing values, imputation, normalization."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import PROCESSED_DIR, REPORTS_DIR

logger = logging.getLogger(__name__)

TARGET_COLUMN = "default"
ID_LIKE = {"ID"}


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if c not in ID_LIKE and c != TARGET_COLUMN and pd.api.types.is_numeric_dtype(df[c])
    ]


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Run assignment preprocessing steps and return processed DataFrame + report dict.
    """
    report: dict = {}
    work = df.copy()

    # Summary statistics
    report["summary_statistics"] = work.describe(include="all").to_dict()

    # Data types
    report["dtypes"] = {col: str(dtype) for col, dtype in work.dtypes.items()}

    # Missing values
    missing = work.isna().sum()
    report["missing_counts"] = {k: int(v) for k, v in missing.items()}
    report["missing_total"] = int(missing.sum())

    numeric_cols = _numeric_columns(work)
    categorical_cols = [
        c for c in work.columns if c not in numeric_cols and c not in ID_LIKE and c != TARGET_COLUMN
    ]

    # Impute numeric with median
    imputed = {}
    for col in numeric_cols:
        if work[col].isna().any():
            med = float(work[col].median())
            work[col] = work[col].fillna(med)
            imputed[col] = med
    report["numeric_imputation_median"] = imputed

    # Mode impute categoricals if any
    for col in categorical_cols:
        if work[col].isna().any():
            mode_val = work[col].mode().iloc[0]
            work[col] = work[col].fillna(mode_val)

    # Normalize numeric features (MinMax 0-1) — keep target raw for EDA
    scaler = MinMaxScaler()
    if numeric_cols:
        work[numeric_cols] = scaler.fit_transform(work[numeric_cols])
    report["normalization"] = {
        "method": "MinMaxScaler",
        "columns": numeric_cols,
        "feature_range": [0.0, 1.0],
    }

    # Also store z-score stats for documentation
    if numeric_cols:
        z = StandardScaler()
        z.fit(df[numeric_cols].fillna(df[numeric_cols].median()))
        report["standard_scaler_means_sample"] = {
            c: float(m) for c, m in zip(numeric_cols[:5], z.mean_[:5])
        }

    processed_path = PROCESSED_DIR / "processed.parquet"
    work.to_parquet(processed_path, index=False)
    report["processed_file"] = str(processed_path)
    report["processed_rows"] = int(len(work))

    report_path = REPORTS_DIR / "preprocessing_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(report), f, indent=2)
    report["report_path"] = str(report_path)

    logger.info("Preprocessing complete: %d rows", len(work))
    return work, report


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj):
            return None
        return float(obj)
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return obj