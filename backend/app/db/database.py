"""Database connection and session management for CampusIQ / VidyaAI.

Configures SQLAlchemy 2.0 engine with connection pooling and health pre-pinging,
provides session factories, Base declarative model, and FastAPI dependency injection.
"""

import logging
from typing import Any, Dict, Generator
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from app.core.config import settings

logger = logging.getLogger(__name__)

# Configure engine connection pooling arguments
_engine_kwargs: Dict[str, Any] = {
    "pool_pre_ping": True,
}

if settings.DATABASE_URL and not settings.DATABASE_URL.startswith("sqlite"):
    _engine_kwargs.update(
        {
            "pool_size": settings.DB_POOL_SIZE,
            "max_overflow": settings.DB_MAX_OVERFLOW,
            "pool_timeout": settings.DB_POOL_TIMEOUT,
            "pool_recycle": settings.DB_POOL_RECYCLE,
        }
    )

# Instantiate engine lazily without opening import-time database connections
engine = create_engine(
    settings.DATABASE_URL or "sqlite:///:memory:",
    **_engine_kwargs,
)

# Create sessionmaker bound to our engine
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


class Base(DeclarativeBase):
    """Base declarative class for all SQLAlchemy ORM models."""

    pass


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped database session.

    Ensures that database connections are safely returned to the pool
    after the HTTP request finishes or in the event of an unhandled exception.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_database_connection(db: Session) -> Dict[str, str]:
    """Execute a lightweight SQL query to verify database connectivity.

    Args:
        db: Active SQLAlchemy Session.

    Returns:
        Dict[str, str]: Status payload containing connection status and database name.

    Raises:
        Exception: If connection or query execution fails.
    """
    result = db.execute(text("SELECT current_database()")).scalar()
    return {
        "database": "connected",
        "database_name": str(result) if result else "",
    }

