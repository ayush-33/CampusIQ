"""Relational Database Models for VidyaAI (CampusIQ).

Exports all SQLAlchemy 2.0 ORM models and registers their table metadata
with the shared DeclarativeBase for application queries and Alembic discovery.
"""

from app.models.citation import CitationModel
from app.models.conversation import ConversationModel
from app.models.conversation_document import ConversationDocumentModel
from app.models.document import DocumentModel
from app.models.job import TaskJobModel
from app.models.message import MessageModel

__all__ = [
    "CitationModel",
    "ConversationDocumentModel",
    "ConversationModel",
    "DocumentModel",
    "MessageModel",
    "TaskJobModel",
]

