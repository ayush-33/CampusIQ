"""CampusIQ / VidyaAI Backend Application Entry Point.

Initializes the FastAPI application, mounts route controllers, registers CORS middleware,
and executes safe startup document reconciliation.
"""

from contextlib import asynccontextmanager
import logging
import os
import sys
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.ask import router as ask_router
from app.api.conversations import router as conversations_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.api.search import router as search_router
from app.core.config import settings
from app.services.document_sync_service import sync_documents_manifest_to_db

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Execute startup and shutdown lifecycle hooks."""
    # Skip startup background sync in unit test runners unless explicitly enabled
    if "pytest" not in sys.modules and os.getenv("TESTING", "").lower() not in ("true", "1") and settings.ENVIRONMENT != "testing":
        try:
            logger.info("Initializing VidyaAI startup document synchronization...")
            sync_stats = sync_documents_manifest_to_db()
            logger.info("Startup synchronization result: %s", sync_stats)
        except Exception as exc:
            logger.error("Startup document synchronization error: %s", exc)
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="AI-powered academic knowledge assistant backend service.",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Register CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register route controllers
app.include_router(health_router, prefix=settings.API_V1_PREFIX)
app.include_router(documents_router, prefix=settings.API_V1_PREFIX)
app.include_router(conversations_router, prefix=settings.API_V1_PREFIX)
app.include_router(search_router, prefix=settings.API_V1_PREFIX)
app.include_router(ask_router, prefix=settings.API_V1_PREFIX)
