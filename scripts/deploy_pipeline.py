#!/usr/bin/env python3
"""Register Prefect deployment with 2-minute schedule (1.5 DataOps)."""
from datetime import timedelta

from prefect.deployments import Deployment
from prefect.server.schemas.schedules import IntervalSchedule

from src.config import DEPLOYMENT_NAME
from src.pipeline.flow import credit_default_pipeline


def main() -> None:
    schedule = IntervalSchedule(interval=timedelta(minutes=2))
    deployment = Deployment.build_from_flow(
        flow=credit_default_pipeline,
        name=DEPLOYMENT_NAME,
        schedule=schedule,
        tags=["bits", "credit-default", "eda"],
        description="Ingest → preprocess → EDA every 2 minutes",
    )
    deployment_id = deployment.apply()
    print(f"Deployment applied: {deployment_id}")
    print("Start a worker: prefect worker start -p default")
    print("Or run agent: prefect agent start -q default")


if __name__ == "__main__":
    main()