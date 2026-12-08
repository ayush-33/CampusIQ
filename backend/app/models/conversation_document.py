"""Conversation-Document association model for VidyaAI.

Defines the many-to-many junction table associating reusable documents
with individual conversations.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING
from sqlalchemy import DateTime, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.database import Base

if TYPE_CHECKING:
    from app.models.conversation import ConversationModel
    from app.models.document import DocumentModel


def utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(timezone.utc)


class ConversationDocumentModel(Base):
    """Many-to-many association linking conversations to reusable documents.

    Preserves the reusable document library architecture:
    - Multiple documents can be attached to one conversation.
    - One document can be referenced by multiple conversations.
    - Removing or deleting a conversation deletes only this association record,
      leaving the source DocumentModel completely intact.
    """

    __tablename__ = "conversation_documents"

    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        primary_key=True,
    )
    document_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
        index=True,
    )
    attached_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    # Bidirectional relationships
    conversation: Mapped["ConversationModel"] = relationship(
        back_populates="document_associations"
    )
    document: Mapped["DocumentModel"] = relationship(
        back_populates="conversation_associations"
    )

