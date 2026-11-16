"""Study session conversation model for VidyaAI.

Represents an individual chat / study session with associated documents and messages.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, List
import uuid
from sqlalchemy import DateTime, String
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.database import Base

if TYPE_CHECKING:
    from app.models.conversation_document import ConversationDocumentModel
    from app.models.document import DocumentModel
    from app.models.message import MessageModel


def utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(timezone.utc)


def generate_uuid() -> str:
    """Generate a clean 32-character hexadecimal UUID string."""
    return uuid.uuid4().hex


class ConversationModel(Base):
    """Represents an interactive study session.

    Contains multiple sequential messages (questions and answers) and
    is linked to one or more selected academic documents via ConversationDocumentModel.
    Safe deletion: Deleting a conversation cascades to messages and association records,
    leaving the source documents in the library untouched.
    """

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        default=generate_uuid,
    )
    title: Mapped[str] = mapped_column(
        String(255),
        default="New Study Session",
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
    messages: Mapped[List["MessageModel"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="MessageModel.created_at",
        passive_deletes=True,
    )
    document_associations: Mapped[List["ConversationDocumentModel"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    documents: Mapped[List["DocumentModel"]] = relationship(
        secondary="conversation_documents",
        back_populates="conversations",
        viewonly=True,
    )

