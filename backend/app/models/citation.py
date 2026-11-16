"""Message citation provenance model for VidyaAI.

Stores academic citation references connecting assistant answers to specific
document chunks and pages retrieved from ChromaDB.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING
import uuid
from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.database import Base

if TYPE_CHECKING:
    from app.models.document import DocumentModel
    from app.models.message import MessageModel


def utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(timezone.utc)


def generate_uuid() -> str:
    """Generate a clean 32-character hexadecimal UUID string."""
    return uuid.uuid4().hex


class CitationModel(Base):
    """Academic citation provenance record associated with an AI message.

    Connects an assistant's generated response to its retrieved evidence
    sources, preserving the document ID, page number, and original ChromaDB chunk ID.
    """

    __tablename__ = "message_citations"

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        default=generate_uuid,
    )
    message_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    document_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source_id: Mapped[str] = mapped_column(
        String(20),
        default="S1",
        nullable=False,
    )
    document_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    page_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )
    chunk_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        index=True,
    )
    excerpt: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    # Relationships
    message: Mapped["MessageModel"] = relationship(
        back_populates="citations"
    )
    document: Mapped["DocumentModel"] = relationship(
        back_populates="citations"
    )

    __table_args__ = (
        Index("ix_message_citations_lookup", "message_id", "document_id"),
    )

