"""Health check endpoint for application liveness verification."""

from typing import Dict
from fastapi import APIRouter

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
