"""Automated tests for database configuration, connection, session management, and health check."""

from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from app.core.config import settings
from app.db.database import (
    Base,
    SessionLocal,
    check_database_connection,
    engine,
    get_db,
)
from app.main import app


@pytest.fixture
def client():
    """Create a TestClient instance."""
    return TestClient(app)


def test_database_settings_loaded():
    """Verify DATABASE_URL is configured and non-empty."""
    assert settings.DATABASE_URL != ""
    assert "postgresql" in settings.DATABASE_URL


def test_database_url_masking():
    """Verify that masked_database_url does not expose sensitive credentials."""
    masked = settings.masked_database_url
    assert masked != ""
    assert "postgres" in masked
    assert "vidyaai" in masked
    assert "***" in masked


def test_session_local_and_engine():
    """Verify engine and SessionLocal factory configuration."""
    assert engine is not None
    assert engine.pool is not None
    session = SessionLocal()
    try:
        assert isinstance(session, Session)
    finally:
        session.close()


def test_get_db_generator():
    """Verify get_db yields an active session and closes it properly."""
    gen = get_db()
    session = next(gen)
    assert isinstance(session, Session)
    with pytest.raises(StopIteration):
        next(gen)


def test_live_database_connection():
    """Verify live connectivity to PostgreSQL server and dedicated test/dev database."""
    with engine.connect() as conn:
        result = conn.execute(text("SELECT current_database()")).scalar()
        assert result in ("vidyaai", "vidyaai_test")


def test_check_database_connection_helper():
    """Verify check_database_connection helper function returns connected status."""
    db = SessionLocal()
    try:
        status_info = check_database_connection(db)
        assert status_info["database"] == "connected"
        assert status_info["database_name"] in ("vidyaai", "vidyaai_test")
    finally:
        db.close()


def test_database_health_endpoint_success(client):
    """Test GET /api/health/database returns HTTP 200 and correct status payload."""
    response = client.get("/api/health/database")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    payload = response.json()
    assert payload["database"] == "connected"
    assert payload["database_name"] in ("vidyaai", "vidyaai_test")


def test_database_health_endpoint_failure_returns_503(client):
    """Test GET /api/health/database returns HTTP 503 when connection fails."""
    def failing_get_db():
        mock_db = MagicMock(spec=Session)
        mock_db.execute.side_effect = OperationalError("connection refused", {}, None)
        try:
            yield mock_db
        finally:
            pass

    app.dependency_overrides[get_db] = failing_get_db
    try:
        response = client.get("/api/health/database")
        assert response.status_code == 503
        data = response.json()
        assert "detail" in data
        assert "Database connection error" in data["detail"]
        assert "connection refused" not in data["detail"]
        assert "@" not in data["detail"]
    finally:
        app.dependency_overrides.pop(get_db, None)


def test_declarative_base_instantiation():
    """Verify Base is properly defined as a DeclarativeBase class."""
    assert Base is not None
    assert hasattr(Base, "metadata")

