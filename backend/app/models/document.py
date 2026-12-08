"""Academic document metadata model for VidyaAI.

Represents uploaded PDFs, their storage paths, extraction/indexing statuses,
and links to conversation sessions, citations, and background jobs.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, List, Optional
import uuid
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Index,
    Integer,
    String,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.database import Base

if TYPE_CHECKING:
    from app.models.citation import CitationModel
    from app.models.conversation import ConversationModel
    from app.models.conversation_document import ConversationDocumentModel
    from app.models.job import TaskJobModel


def utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(timezone.utc)


def generate_uuid() -> str:
    """Generate a clean 32-character hexadecimal UUID string."""
    return uuid.uuid4().hex


class DocumentModel(Base):
    """Metadata record for an uploaded academic PDF document.

    Preserves 100% compatibility with existing 32-hex character document IDs
    (e.g. 'da0ab2bb01b34c61959ff4b61fadfbe1') used across uploads, chunks,
    ChromaDB vectors, and citations.
    """

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        default=generate_uuid,
    )
    title: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )
    filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
    )
    stored_filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        unique=True,
    )
    file_path: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
    )
    file_size: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )
    content_type: Mapped[str] = mapped_column(
        String(100),
        default="application/pdf",
        nullable=False,
    )
    sha256_hash: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        index=True,
    )
    processing_status: Mapped[str] = mapped_column(
        String(50),
        default="pending",
        nullable=False,
        index=True,
    )
    indexing_status: Mapped[str] = mapped_column(
        String(50),
        default="pending",
        nullable=False,
        index=True,
    )
    total_pages: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    total_chunks: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    # Relationships
    conversation_associations: Mapped[List["ConversationDocumentModel"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    conversations: Mapped[List["ConversationModel"]] = relationship(
        secondary="conversation_documents",
        back_populates="documents",
        viewonly=True,
    )
    citations: Mapped[List["CitationModel"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    jobs: Mapped[List["TaskJobModel"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    __table_args__ = (
        CheckConstraint(
            "processing_status IN ('pending', 'processing', 'completed', 'failed')",
            name="ck_documents_processing_status",
        ),
        CheckConstraint(
            "indexing_status IN ('pending', 'indexing', 'completed', 'failed')",
            name="ck_documents_indexing_status",
        ),
        CheckConstraint(
            "file_size >= 0",
            name="ck_documents_file_size_positive",
        ),
        CheckConstraint(
            "total_pages >= 0",
            name="ck_documents_total_pages_non_negative",
        ),
        CheckConstraint(
            "total_chunks >= 0",
            name="ck_documents_total_chunks_non_negative",
        ),
        Index("ix_documents_statuses", "processing_status", "indexing_status"),
        Index(
            "uq_documents_completed_sha256",
            "sha256_hash",
            unique=True,
            postgresql_where=text("indexing_status = 'completed'"),
            sqlite_where=text("indexing_status = 'completed'"),
        ),
    )

