"""Automated tests for the health-check endpoint."""

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_check_status_and_payload():
    """Test that GET /api/health returns HTTP 200 and {'status': 'ok'}."""
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"status": "ok"}
