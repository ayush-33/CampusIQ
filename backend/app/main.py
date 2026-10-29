"""CampusIQ Backend Application Entry Point.

Initializes the FastAPI application, mounts route controllers, and sets application metadata.
"""

from fastapi import FastAPI
from app.api.ask import router as ask_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.api.search import router as search_router
from app.core.config import settings

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="AI-powered academic knowledge assistant backend service.",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Register route controllers
app.include_router(health_router, prefix=settings.API_V1_PREFIX)
app.include_router(documents_router, prefix=settings.API_V1_PREFIX)
app.include_router(search_router, prefix=settings.API_V1_PREFIX)
app.include_router(ask_router, prefix=settings.API_V1_PREFIX)
