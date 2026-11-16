"""Tests for CORS configuration and OPTIONS preflight requests."""

import pytest
from fastapi.testclient import TestClient
from app.core.config import settings
from app.main import app

client = TestClient(app)


def test_cors_preflight_allowed_origin():
    """Verify OPTIONS preflight request from allowed development origin succeeds with correct headers."""
    headers = {
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Content-Type",
    }
    response = client.options("/api/documents/upload", headers=headers)
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert response.headers.get("access-control-allow-credentials") == "true"
    allow_methods = response.headers.get("access-control-allow-methods", "")
    assert "POST" in allow_methods or "*" in allow_methods


def test_cors_preflight_conversation_endpoint():
    """Verify OPTIONS preflight on conversation endpoint succeeds."""
    headers = {
        "Origin": "http://127.0.0.1:5173",
        "Access-Control-Request-Method": "PATCH",
        "Access-Control-Request-Headers": "Content-Type",
    }
    response = client.options("/api/conversations/123", headers=headers)
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"
    assert response.headers.get("access-control-allow-credentials") == "true"


def test_cors_unauthorized_origin_rejected():
    """Verify that an untrusted origin does not receive access-control-allow-origin header."""
    headers = {
        "Origin": "http://evil-attacker.com",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Content-Type",
    }
    response = client.options("/api/documents/upload", headers=headers)
    # Untrusted origin should NOT have access-control-allow-origin header matching the attacker
    assert response.headers.get("access-control-allow-origin") != "http://evil-attacker.com"


def test_cors_settings_contain_expected_development_origins():
    """Verify settings.CORS_ORIGINS contains required frontend origins."""
    assert "http://localhost:5173" in settings.CORS_ORIGINS
    assert "http://127.0.0.1:5173" in settings.CORS_ORIGINS

