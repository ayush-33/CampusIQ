"""Automated tests for Pytest database isolation and safety guard."""

import pytest
from sqlalchemy import text
from app.core.config import settings
from app.db.database import engine
from tests.conftest import validate_database_safety


def test_safety_guard_blocks_dev_database():
    """Verify that targeting live development database 'vidyaai' raises RuntimeError."""
    with pytest.raises(RuntimeError) as exc_info:
        validate_database_safety("postgresql+psycopg://postgres:Ayush2004@localhost:5432/vidyaai")
    assert "CRITICAL SAFETY GUARD VIOLATION" in str(exc_info.value)
    assert "vidyaai" in str(exc_info.value)


def test_safety_guard_blocks_dev_database_case_insensitive():
    """Verify that case-insensitive match on 'VIDYAAI' is also blocked."""
    with pytest.raises(RuntimeError) as exc_info:
        validate_database_safety("postgresql+psycopg://postgres:Ayush2004@localhost:5432/VIDYAAI")
    assert "CRITICAL SAFETY GUARD VIOLATION" in str(exc_info.value)


def test_safety_guard_permits_test_database():
    """Verify that dedicated test database 'vidyaai_test' is permitted without error."""
    # Should not raise
    validate_database_safety("postgresql+psycopg://postgres:Ayush2004@localhost:5432/vidyaai_test")
    validate_database_safety("sqlite:///:memory:")


def test_active_test_session_targets_test_database():
    """Verify that active engine during pytest runs against vidyaai_test."""
    with engine.connect() as conn:
        current_db = conn.execute(text("SELECT current_database();")).scalar()
        assert current_db == "vidyaai_test"

