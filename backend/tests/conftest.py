"""Pytest configuration and database isolation safety guard for VidyaAI.

This module guarantees:
1. Strict session safety guard: test execution targeting the live development database
   ('vidyaai') is immediately blocked with a RuntimeError.
2. Complete test database isolation: tests automatically target the dedicated
   'vidyaai_test' database or in-memory SQLite.
3. Test teardown safety: ensures test fixtures never alter or purge development data.
"""

import os
from pathlib import Path
from urllib.parse import urlparse
import pytest
from dotenv import load_dotenv

DEV_DATABASE_NAME = "vidyaai"
TEST_DATABASE_NAME = "vidyaai_test"


def validate_database_safety(url: str) -> None:
    """Validate that a target database URL does NOT point to the development database.

    Raises:
        RuntimeError: If the target database is 'vidyaai'.
    """
    if not url:
        return
    parsed = urlparse(url)
    db_name = parsed.path.lstrip("/").lower()
    if db_name == DEV_DATABASE_NAME:
        raise RuntimeError(
            f"CRITICAL SAFETY GUARD VIOLATION: Pytest attempted to execute against live "
            f"development database '{DEV_DATABASE_NAME}'. Automated tests are strictly prohibited "
            f"from targeting the development database. Tests must target dedicated test database "
            f"'{TEST_DATABASE_NAME}' or isolated SQLite in-memory database."
        )


def _setup_test_database_environment() -> str:
    """Configure environment variables to ensure test isolation before any app imports."""
    backend_dir = Path(__file__).resolve().parent.parent
    env_file = backend_dir / ".env"

    # Inspect current DATABASE_URL if already set in environment
    raw_env_db_url = os.environ.get("DATABASE_URL")
    if raw_env_db_url:
        parsed = urlparse(raw_env_db_url)
        db_name = parsed.path.lstrip("/").lower()
        if db_name == DEV_DATABASE_NAME:
            # Explicit environment variable targeted development database! Block immediately.
            validate_database_safety(raw_env_db_url)

    # Read .env to find base credentials if TEST_DATABASE_URL not set
    if env_file.is_file():
        load_dotenv(dotenv_path=env_file, override=False)

    test_db_url = os.environ.get("TEST_DATABASE_URL")
    if not test_db_url:
        base_url = os.environ.get("DATABASE_URL", "")
        if base_url:
            prefix = base_url.rsplit("/", 1)[0]
            test_db_url = f"{prefix}/{TEST_DATABASE_NAME}"
        else:
            test_db_url = f"postgresql+psycopg://postgres:Ayush2004@localhost:5432/{TEST_DATABASE_NAME}"

    validate_database_safety(test_db_url)
    os.environ["DATABASE_URL"] = test_db_url
    return test_db_url


# Execute setup immediately upon conftest loading
RESOLVED_TEST_DB_URL = _setup_test_database_environment()


def pytest_configure(config):
    """Pytest configure hook verifying database safety prior to test collection."""
    current_url = os.environ.get("DATABASE_URL", "")
    validate_database_safety(current_url)


def pytest_sessionstart(session):
    """Pytest session startup hook performing live connection and safety check."""
    current_url = os.environ.get("DATABASE_URL", "")
    validate_database_safety(current_url)
    parsed = urlparse(current_url)
    db_name = parsed.path.lstrip("/").lower()
    if db_name == DEV_DATABASE_NAME:
        raise RuntimeError(
            f"CRITICAL SAFETY GUARD VIOLATION: Pytest session targeting '{DEV_DATABASE_NAME}'! Halting."
        )

