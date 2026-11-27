"""FastAPI application — built-in + local pipeline APIs (Sub-objective 2)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.config import (
    ARTIFACTS_DIR,
    DEPLOYMENT_NAME,
    FLOW_NAME,
    REPORTS_DIR,
    ROOT_DIR,
)
from src.pipeline.run_log import read_run_logs

app = FastAPI(
    title="Credit Default ML Data Pipeline API",
    description=(
        "REST APIs for pipeline flow metadata, deployment, dataset reports, "
        "and recent run logs. Use with Postman/curl for assignment 3.x."
    ),
    version="1.0.0",
)

PREFECT_API_URL = os.getenv("PREFECT_API_URL", "http://127.0.0.1:4200/api")


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "credit-default-ml-api"


class ApplicationInfo(BaseModel):
    """At least four application details for 3.2."""
    flow_name: str
    deployment_name: str
    prefect_api_url: str
    project_root: str
    artifacts_directory: str
    python_pipeline_modules: list[str] = Field(
        default_factory=lambda: ["ingestion", "preprocessing", "eda"]
    )


@app.get("/health", response_model=HealthResponse, tags=["Application"])
def health() -> HealthResponse:
    return HealthResponse()


@app.get("/api/v1/application", response_model=ApplicationInfo, tags=["Application"])
def application_details() -> ApplicationInfo:
    """3.1 / 3.2 — Key application metadata."""
    return ApplicationInfo(
        flow_name=FLOW_NAME,
        deployment_name=DEPLOYMENT_NAME,
        prefect_api_url=PREFECT_API_URL,
        project_root=str(ROOT_DIR),
        artifacts_directory=str(ARTIFACTS_DIR),
    )


@app.get("/api/v1/pipeline/runs", tags=["Pipeline"])
def pipeline_runs(limit: int = 20) -> dict[str, Any]:
    """Recent pipeline executions from local run log (dashboard companion)."""
    logs = read_run_logs(limit=limit)
    return {"count": len(logs), "runs": logs}


@app.get("/api/v1/reports/preprocessing", tags=["Reports"])
def preprocessing_report():
    path = REPORTS_DIR / "preprocessing_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run the pipeline first.")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/v1/reports/eda", tags=["Reports"])
def eda_report():
    path = REPORTS_DIR / "eda_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run the pipeline first.")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/v1/prefect/flows", tags=["Prefect API"])
async def prefect_flows():
    """
    3.1 — Retrieve flow definitions from Prefect's built-in API (when server/cloud is up).
    """
    import httpx

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            r = await client.post(
                f"{PREFECT_API_URL}/flows/filter",
                json={"offset": 0, "limit": 50},
            )
        except httpx.ConnectError:
            raise HTTPException(
                status_code=503,
                detail=f"Prefect API unreachable at {PREFECT_API_URL}. Start `prefect server start`.",
            )
    if r.status_code != 200:
        raise HTTPException(status_code=r.status_code, detail=r.text)
    return r.json()


@app.get("/api/v1/prefect/deployments", tags=["Prefect API"])
async def prefect_deployments():
    """3.1 — List deployments (schedule, flow name) from Prefect API."""
    import httpx

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            r = await client.post(
                f"{PREFECT_API_URL}/deployments/filter",
                json={"offset": 0, "limit": 50},
            )
        except httpx.ConnectError:
            raise HTTPException(
                status_code=503,
                detail=f"Prefect API unreachable at {PREFECT_API_URL}.",
            )
    if r.status_code != 200:
        raise HTTPException(status_code=r.status_code, detail=r.text)
    return r.json()


@app.get("/api/v1/prefect/flow-runs", tags=["Prefect API"])
async def prefect_flow_runs(limit: int = 10):
    """3.1 — Recent flow runs from Prefect Cloud / Server dashboard API."""
    import httpx

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            r = await client.post(
                f"{PREFECT_API_URL}/flow_runs/filter",
                json={"offset": 0, "limit": limit, "sort": "EXPECTED_START_TIME_DESC"},
            )
        except httpx.ConnectError:
            raise HTTPException(
                status_code=503,
                detail=f"Prefect API unreachable at {PREFECT_API_URL}.",
            )
    if r.status_code != 200:
        raise HTTPException(status_code=r.status_code, detail=r.text)
    return r.json()