"""Prefect flow: ingest → preprocess → EDA (DataOps 1.5)."""
from __future__ import annotations

import logging
import time
import uuid

from prefect import flow, get_run_logger, task

from src.data.eda import run_eda
from src.data.ingestion import ingestion_summary, load_raw_dataframe
from src.data.preprocessing import preprocess
from src.pipeline.run_log import append_run_log

logger = logging.getLogger(__name__)


@task(name="ingest-data", retries=2, retry_delay_seconds=10)
def ingest_task():
    df = load_raw_dataframe()
    meta = ingestion_summary(df)
    return df, meta


@task(name="preprocess-data")
def preprocess_task(df):
    processed, report = preprocess(df)
    return processed, report


@task(name="eda")
def eda_task(df):
    return run_eda(df)


@flow(name="credit-default-ml-pipeline", log_prints=True)
def credit_default_pipeline():
    """Automated workflow for preprocessing and EDA."""
    run_logger = get_run_logger()
    run_id = str(uuid.uuid4())
    started = time.perf_counter()

    try:
        df, ingest_meta = ingest_task()
        run_logger.info("Ingested %s rows", ingest_meta["row_count"])

        processed, prep_report = preprocess_task(df)
        run_logger.info(
            "Preprocessed; missing_total=%s",
            prep_report.get("missing_total"),
        )

        eda_report = eda_task(processed)
        run_logger.info("EDA saved to %s", eda_report.get("report_path"))

        duration_s = round(time.perf_counter() - started, 2)
        entry = {
            "run_id": run_id,
            "status": "success",
            "duration_seconds": duration_s,
            "ingestion": ingest_meta,
            "preprocessing": {
                "missing_total": prep_report.get("missing_total"),
                "normalization": prep_report.get("normalization"),
                "processed_rows": prep_report.get("processed_rows"),
            },
            "eda": {
                "top_correlations": list(
                    (eda_report.get("feature_target_correlation") or {}).items()
                )[:5],
                "feature_importance_top5": dict(
                    list((eda_report.get("feature_importance_top15") or {}).items())[:5]
                ),
                "figures": eda_report.get("figures"),
            },
        }
        append_run_log(entry)
        return entry
    except Exception as exc:
        duration_s = round(time.perf_counter() - started, 2)
        append_run_log(
            {
                "run_id": run_id,
                "status": "failed",
                "duration_seconds": duration_s,
                "error": str(exc),
            }
        )
        run_logger.error("Pipeline failed: %s", exc)
        raise


if __name__ == "__main__":
    credit_default_pipeline()