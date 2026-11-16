"""Database package for CampusIQ / VidyaAI.

Provides SQLAlchemy engine, session maker, declarative base, and dependency injection utilities.
"""

from app.db.database import (
    Base,
    SessionLocal,
    check_database_connection,
    engine,
    get_db,
)

__all__ = [
    "Base",
    "SessionLocal",
    "check_database_connection",
    "engine",
    "get_db",
]

