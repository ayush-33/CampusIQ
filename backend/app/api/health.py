"""Health check endpoints for application and database liveness verification."""

import logging
from typing import Dict
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from app.db.database import check_database_connection, get_db

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    summary="Service Health Check",
    response_description="Service status payload",
)
async def health_check() -> Dict[str, str]:
    """Basic liveness check verifying that the FastAPI server is running.

    This check is completely decoupled from external AI models, ChromaDB,
    or document extraction services.
    """
    return {"status": "ok"}


@router.get(
    "/health/database",
    summary="Database Health Check",
    response_description="Database connection status payload",
    responses={
        200: {
            "description": "Database is reachable and responding.",
            "content": {
                "application/json": {
                    "example": {"database": "connected", "database_name": "vidyaai"}
                }
            },
        },
        503: {
            "description": "Database is unreachable or failed to respond.",
            "content": {
                "application/json": {
                    "example": {"detail": "Database connection error"}
                }
            },
        },
    },
)
def database_health_check(
    db: Session = Depends(get_db),
) -> Dict[str, str]:
    """Verify live connectivity to the PostgreSQL relational database.

    Executes a lightweight query to inspect the database name and ensure
    the connection pool is operational. Returns HTTP 503 if unavailable.
    """
    try:
        return check_database_connection(db)
    except SQLAlchemyError as exc:
        logger.error("Database health check failed: %s", exc.__class__.__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection error: unable to reach database",
        ) from None
    except Exception as exc:
        logger.error("Unexpected error during database health check: %s", exc.__class__.__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection error: unexpected failure",
        ) from None
