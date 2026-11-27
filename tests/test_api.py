"""API tests — HTTP status codes for assignment 3.3."""
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_returns_200():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_application_details_returns_200_and_fields():
    r = client.get("/api/v1/application")
    assert r.status_code == 200
    body = r.json()
    assert "flow_name" in body
    assert "deployment_name" in body
    assert "prefect_api_url" in body
    assert "artifacts_directory" in body
    assert len(body) >= 4


def test_pipeline_runs_returns_200():
    r = client.get("/api/v1/pipeline/runs")
    assert r.status_code == 200
    assert "runs" in r.json()