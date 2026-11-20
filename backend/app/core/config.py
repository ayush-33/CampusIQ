"""Centralized application configuration.

Loads configuration from environment variables and a local backend .env file.
All paths are resolved predictably relative to the backend root directory.
"""

import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

# Path to backend root directory
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent

# Load local .env file if present
ENV_FILE = BACKEND_DIR / ".env"
load_dotenv(dotenv_path=ENV_FILE)


class Settings:
    """Application settings and configuration parameters."""

    def __init__(self) -> None:
        self.PROJECT_NAME: str = os.getenv("PROJECT_NAME", "CampusIQ")
        self.VERSION: str = os.getenv("VERSION", "0.1.0")
        self.API_V1_PREFIX: str = os.getenv("API_V1_PREFIX", "/api")
        self.ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")

        # CORS Settings
        raw_cors = os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
        )
        self.CORS_ORIGINS: List[str] = [
            origin.strip()
            for origin in raw_cors.split(",")
            if origin.strip()
        ]

        # Document storage & upload settings (Phase 3)
        self.UPLOAD_DIR: Path = Path(
            os.getenv("UPLOAD_DIR", str(BACKEND_DIR / "uploads"))
        ).resolve()
        self.METADATA_FILE: Path = Path(
            os.getenv("METADATA_FILE", str(BACKEND_DIR / "data" / "documents.json"))
        ).resolve()
        # Maximum allowed upload size in bytes (default: 10 MiB)
        self.MAX_UPLOAD_SIZE_BYTES: int = int(
            os.getenv("MAX_UPLOAD_SIZE_BYTES", str(10 * 1024 * 1024))
        )

        # Text extraction and chunking settings (Phase 4)
        self.CHUNKS_DIR: Path = Path(
            os.getenv("CHUNKS_DIR", str(BACKEND_DIR / "data" / "chunks"))
        ).resolve()
        self.CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
        self.CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))

        # Dense Vector Embeddings Settings (Phase 5)
        self.EMBEDDING_MODEL_NAME: str = os.getenv(
            "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "384"))
        self.EMBEDDING_BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

        # Persistent ChromaDB Vector Store Settings (Phase 5)
        self.CHROMA_PERSIST_DIR: Path = Path(
            os.getenv("CHROMA_PERSIST_DIR", str(BACKEND_DIR / "data" / "chroma"))
        ).resolve()
        self.CHROMA_COLLECTION_NAME: str = os.getenv(
            "CHROMA_COLLECTION_NAME", "campusiq_chunks"
        )

        # Semantic Retrieval Settings (Phase 1)
        try:
            raw_min_sim = float(os.getenv("RETRIEVAL_MIN_SIMILARITY", "0.0"))
        except (ValueError, TypeError):
            raw_min_sim = 0.0
        self.RETRIEVAL_MIN_SIMILARITY: float = max(0.0, min(1.0, raw_min_sim))

        # Grounded Answer Generation with Google Gemini (Phase 7)
        self.GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
        self.GEMINI_MODEL_NAME: str = (
            os.getenv("GEMINI_MODEL_NAME", "gemini-3.5-flash-lite").strip()
            or "gemini-3.5-flash-lite"
        )

        try:
            raw_timeout = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30.0"))
        except (ValueError, TypeError):
            raw_timeout = 30.0
        self.GEMINI_TIMEOUT_SECONDS: float = max(5.0, min(120.0, raw_timeout))

        try:
            raw_max_tokens = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "1024"))
        except (ValueError, TypeError):
            raw_max_tokens = 1024
        self.GEMINI_MAX_OUTPUT_TOKENS: int = max(128, min(8192, raw_max_tokens))

        # Conversational RAG History Settings (Phase 4)
        try:
            raw_history_limit = int(os.getenv("CONVERSATION_HISTORY_LIMIT", "6"))
        except (ValueError, TypeError):
            raw_history_limit = 6
        self.CONVERSATION_HISTORY_LIMIT: int = max(1, min(20, raw_history_limit))

        # Contextual Query Rewriter Settings (Phase 4.2)
        try:
            raw_rewriter_timeout = float(
                os.getenv("QUERY_REWRITER_TIMEOUT_SECONDS", "15.0")
            )
        except (ValueError, TypeError):
            raw_rewriter_timeout = 15.0
        self.QUERY_REWRITER_TIMEOUT_SECONDS: float = max(
            10.0, min(30.0, raw_rewriter_timeout)
        )

        try:
            raw_rewriter_max_tokens = int(
                os.getenv("QUERY_REWRITER_MAX_OUTPUT_TOKENS", "100")
            )
        except (ValueError, TypeError):
            raw_rewriter_max_tokens = 100
        self.QUERY_REWRITER_MAX_OUTPUT_TOKENS: int = max(
            30, min(256, raw_rewriter_max_tokens)
        )

        # PostgreSQL Relational Database Settings (Phase 2)
        self.DATABASE_URL: str = os.getenv("DATABASE_URL", "").strip()
        try:
            self.DB_POOL_SIZE: int = int(os.getenv("DB_POOL_SIZE", "5"))
        except (ValueError, TypeError):
            self.DB_POOL_SIZE = 5

        try:
            self.DB_MAX_OVERFLOW: int = int(os.getenv("DB_MAX_OVERFLOW", "10"))
        except (ValueError, TypeError):
            self.DB_MAX_OVERFLOW = 10

        try:
            self.DB_POOL_TIMEOUT: int = int(os.getenv("DB_POOL_TIMEOUT", "30"))
        except (ValueError, TypeError):
            self.DB_POOL_TIMEOUT = 30

        try:
            self.DB_POOL_RECYCLE: int = int(os.getenv("DB_POOL_RECYCLE", "1800"))
        except (ValueError, TypeError):
            self.DB_POOL_RECYCLE = 1800

    @property
    def masked_database_url(self) -> str:
        """Return the database connection URL with credentials safely masked."""
        if not self.DATABASE_URL:
            return ""
        try:
            from sqlalchemy.engine import make_url

            url = make_url(self.DATABASE_URL)
            return url.render_as_string(hide_password=True)
        except Exception:
            return "postgresql+psycopg://***"


settings = Settings()
