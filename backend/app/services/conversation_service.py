"""Conversation management service for VidyaAI.

Implements business logic for managing interactive study sessions, message histories,
citations, and many-to-many reusable document associations in PostgreSQL.
"""

from datetime import datetime, timedelta, timezone
import logging
import re
from typing import Any, List, Optional, Tuple
import uuid
from sqlalchemy import distinct, func, select
from sqlalchemy.orm import Session, joinedload, selectinload
from app.core.config import settings
from app.models.citation import CitationModel
from app.models.conversation import ConversationModel
from app.models.conversation_document import ConversationDocumentModel
from app.models.document import DocumentModel
from app.models.message import MessageModel
from app.schemas.conversation import (
    AttachedDocumentResponse,
    ConversationCreate,
    ConversationDetail,
    ConversationSummary,
    ConversationTurn,
    ConversationUpdate,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Domain Exceptions
# ---------------------------------------------------------------------------


class ConversationError(Exception):
    """Base exception for all conversation service operations."""

    pass


class ConversationNotFoundError(ConversationError):
    """Raised when a requested conversation ID does not exist."""

    pass


class DocumentNotFoundError(ConversationError):
    """Raised when a requested document ID does not exist in the library."""

    pass


class DocumentNotIndexedError(ConversationError):
    """Raised when attempting to attach a document that is not fully indexed."""

    pass


class AssociationNotFoundError(ConversationError):
    """Raised when a document is not associated with the requested conversation."""

    pass


class InvalidConversationDataError(ConversationError):
    """Raised when conversation or message parameters fail domain validation."""

    pass


class AttachmentChangedError(ConversationError):
    """Raised when attached documents are modified concurrently during answer generation."""

    pass


# ---------------------------------------------------------------------------
# Title Generation and Defaults (Stage 3.2A)
# ---------------------------------------------------------------------------

DEFAULT_CONVERSATION_TITLE = "New Study Session"

GREETING_PATTERN = re.compile(
    r"^(?:(?:hi|hello|hey|heyy|greetings|howdy|good\s+(?:morning|afternoon|evening))\s*[,!?:-]*\s*)*"
    r"(?:hi|hello|hey|heyy|greetings|howdy|good\s+(?:morning|afternoon|evening)|"
    r"how\s+are\s+you(?:\s+doing)?|how\s+is\s+it\s+going|how['’]s\s+it\s+going|what['’]s\s+up|whats\s+up|"
    r"who\s+are\s+you|thank\s+you|thanks|thx)[\s!?. ,;:]*$",
    re.IGNORECASE,
)

FILLER_PREFIXES = re.compile(
    r"^(?:(?:hi|hello|hey)\s*[,!?:-]*\s*)?"
    r"(?:what\s+is\s+(?:the\s+|an\s+|a\s+)?|what\s+are\s+(?:the\s+)?|how\s+does\s+|how\s+do\s+|"
    r"can\s+you\s+(?:explain\s+|tell\s+me\s+about\s+)?|could\s+you\s+(?:explain\s+|tell\s+me\s+about\s+)?|"
    r"explain\s+(?:the\s+|to\s+me\s+)?|summarize\s+(?:the\s+)?|tell\s+me\s+about\s+|give\s+me\s+an\s+overview\s+of\s+|"
    r"define\s+|describe\s+|please\s+explain\s+|please\s+tell\s+me\s+)",
    re.IGNORECASE,
)


def generate_conversation_title(query: str) -> str:
    """Generate a clean, deterministic 3-6 word title from a user query.

    Rules:
    - Strips greetings and question filler prefixes.
    - If pure greeting/acknowledgement (e.g. 'hi how are you doing'), falls back to 'General Inquiry'.
    - Strips trailing punctuation.
    - Limits to at most 6 words.
    - Limits length to at most 40 characters with ellipsis.
    - Capitalizes the title cleanly.
    - Defaults to 'New Chat' if empty.
    """
    cleaned = (query or "").strip()
    if not cleaned:
        return "New Chat"

    if GREETING_PATTERN.match(cleaned):
        return "General Inquiry"

    trimmed = FILLER_PREFIXES.sub("", cleaned).strip()
    if not trimmed:
        trimmed = cleaned

    trimmed = re.sub(r"[?!.,;:]+$", "", trimmed).strip()
    if not trimmed:
        return "New Chat"

    words = trimmed.split()
    if len(words) > 6:
        title = " ".join(words[:6]) + "..."
    else:
        title = " ".join(words)

    if len(title) > 40:
        title = title[:37].rstrip() + "..."

    if not title:
        return "New Chat"

    return title[0].upper() + title[1:]


# ---------------------------------------------------------------------------
# Service Implementation
# ---------------------------------------------------------------------------


class ConversationService:
    """Service handling conversation lifecycle, document attachments, and history."""

    def create_conversation(
        self,
        db: Session,
        data: Optional[ConversationCreate] = None,
    ) -> ConversationModel:
        """Create a new study session conversation.

        Args:
            db: Active SQLAlchemy database session.
            data: Optional creation payload with custom title.

        Returns:
            ConversationModel: Newly created conversation record.
        """
        title = "New Study Session"
        if data and data.title:
            title = data.title

        conversation = ConversationModel(
            id=uuid.uuid4().hex,
            title=title,
        )
        db.add(conversation)
        try:
            db.commit()
            db.refresh(conversation)
            return conversation
        except Exception:
            db.rollback()
            raise

    def get_conversations(
        self,
        db: Session,
        skip: int = 0,
        limit: int = 20,
    ) -> Tuple[List[ConversationSummary], int]:
        """List conversations ordered by most recent interaction with pagination.

        Uses an aggregate query to compute message and document counts efficiently
        without N+1 query overhead.

        Args:
            db: Active SQLAlchemy database session.
            skip: Number of records to skip for pagination.
            limit: Maximum number of records to return.

        Returns:
            Tuple[List[ConversationSummary], int]: List of conversation summaries and total count.
        """
        stmt = (
            select(
                ConversationModel,
                func.count(distinct(MessageModel.id)).label("msg_count"),
                func.count(distinct(ConversationDocumentModel.document_id)).label("doc_count"),
            )
            .outerjoin(MessageModel, MessageModel.conversation_id == ConversationModel.id)
            .outerjoin(
                ConversationDocumentModel,
                ConversationDocumentModel.conversation_id == ConversationModel.id,
            )
            .group_by(ConversationModel.id)
            .order_by(ConversationModel.updated_at.desc(), ConversationModel.id.asc())
            .offset(skip)
            .limit(limit)
        )

        rows = db.execute(stmt).all()
        summaries: List[ConversationSummary] = [
            ConversationSummary(
                id=row[0].id,
                title=row[0].title,
                created_at=row[0].created_at,
                updated_at=row[0].updated_at,
                message_count=row[1],
                document_count=row[2],
            )
            for row in rows
        ]

        total = db.scalar(select(func.count(ConversationModel.id))) or 0
        return summaries, total

    def get_conversation(
        self,
        db: Session,
        conversation_id: str,
    ) -> ConversationDetail:
        """Retrieve a single conversation with attached document metadata.

        Eager-loads attached documents and calculates message count without
        loading the full message thread.

        Args:
            db: Active SQLAlchemy database session.
            conversation_id: Unique conversation identifier.

        Returns:
            ConversationDetail: Complete conversation metadata and attached documents.

        Raises:
            ConversationNotFoundError: If conversation does not exist.
        """
        stmt = (
            select(ConversationModel)
            .where(ConversationModel.id == conversation_id)
            .options(
                selectinload(ConversationModel.document_associations).joinedload(
                    ConversationDocumentModel.document
                )
            )
        )
        conversation = db.scalar(stmt)
        if conversation is None:
            raise ConversationNotFoundError(
                f"Conversation '{conversation_id}' not found."
            )

        msg_count = (
            db.scalar(
                select(func.count(MessageModel.id)).where(
                    MessageModel.conversation_id == conversation_id
                )
            )
            or 0
        )

        attached_docs: List[AttachedDocumentResponse] = []
        for assoc in conversation.document_associations:
            if assoc.document:
                attached_docs.append(AttachedDocumentResponse.model_validate(assoc.document))

        return ConversationDetail(
            id=conversation.id,
            title=conversation.title,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
            document_count=len(attached_docs),
            message_count=msg_count,
            documents=attached_docs,
        )

    def update_conversation(
        self,
        db: Session,
        conversation_id: str,
        data: ConversationUpdate,
    ) -> ConversationModel:
        """Update permitted conversation fields (e.g. title rename).

        Args:
            db: Active SQLAlchemy database session.
            conversation_id: Unique conversation identifier.
            data: Validated update payload.

        Returns:
            ConversationModel: Updated conversation record.

        Raises:
            ConversationNotFoundError: If conversation does not exist.
            InvalidConversationDataError: If title validation fails.
        """
        conversation = db.get(ConversationModel, conversation_id)
        if conversation is None:
            raise ConversationNotFoundError(
                f"Conversation '{conversation_id}' not found."
            )

        # Update title only if explicitly provided in request fields
        if "title" in data.model_fields_set:
            if data.title is None:
                raise InvalidConversationDataError("Conversation title cannot be null.")
            conversation.title = data.title
            conversation.updated_at = datetime.now(timezone.utc)

        try:
            db.commit()
            db.refresh(conversation)
            return conversation
        except Exception:
            db.rollback()
            raise

    def delete_conversation(
        self,
        db: Session,
        conversation_id: str,
    ) -> None:
        """Delete a conversation, cascading to messages, citations, and association rows.

        Preserves all reusable DocumentModel records, filesystem PDFs, and ChromaDB vectors.

        Args:
            db: Active SQLAlchemy database session.
            conversation_id: Unique conversation identifier.

        Raises:
            ConversationNotFoundError: If conversation does not exist.
        """
        conversation = db.get(ConversationModel, conversation_id)
        if conversation is None:
            raise ConversationNotFoundError(
                f"Conversation '{conversation_id}' not found."
            )

        db.delete(conversation)
        try:
            db.commit()
        except Exception:
            db.rollback()
            raise

    def attach_document(
        self,
        db: Session,
        conversation_id: str,
        document_id: str,
    ) -> ConversationDocumentModel:
        """Attach a reusable academic document to a conversation idempotently.

        If the document is already attached, returns the existing association record
        without raising an error or creating duplicate rows.

        Args:
            db: Active SQLAlchemy database session.
            conversation_id: Unique conversation identifier.
            document_id: Unique document identifier.

        Returns:
            ConversationDocumentModel: Association record.

        Raises:
            ConversationNotFoundError: If conversation does not exist.
            DocumentNotFoundError: If document does not exist.
        """
        stmt = (
            select(ConversationModel)
            .where(ConversationModel.id == conversation_id)
            .with_for_update()
        )
        conversation = db.scalar(stmt)
        if conversation is None:
            raise ConversationNotFoundError(
                f"Conversation '{conversation_id}' not found."
            )

        document = db.get(DocumentModel, document_id)
        if document is None:
            raise DocumentNotFoundError(
                f"Document '{document_id}' not found in document library."
            )

        if document.indexing_status != "completed":
            raise DocumentNotIndexedError(
                f"Cannot attach document '{document_id}' with indexing status '{document.indexing_status}'. "
                f"Only successfully indexed documents can be attached to conversations."
            )

        # Idempotent check: return existing association if already linked
        existing = db.get(ConversationDocumentModel, (conversation_id, document_id))
        if existing is not None:
            return existing

        assoc = ConversationDocumentModel(
            conversation_id=conversation_id,
            document_id=document_id,
        )
        conversation.updated_at = datetime.now(timezone.utc)
        db.add(assoc)
        try:
            db.commit()
            db.refresh(assoc)
            return assoc
        except Exception:
            db.rollback()
            raise

    def detach_document(
        self,
        db: Session,
        conversation_id: str,
        document_id: str,
    ) -> None:
        """Remove a document association from a conversation.

        Preserves the source DocumentModel record in the document library.

        Args:
            db: Active SQLAlchemy database session.
            conversation_id: Unique conversation identifier.
            document_id: Unique document identifier to detach.

        Raises:
            ConversationNotFoundError: If conversation does not exist.
            AssociationNotFoundError: If document is not attached to this conversation.
        """
        stmt = (
            select(ConversationModel)
            .where(ConversationModel.id == conversation_id)
            .with_for_update()
        )
        conversation = db.scalar(stmt)
        if conversation is None:
            raise ConversationNotFoundError(
                f"Conversation '{conversation_id}' not found."
            )

        assoc = db.get(ConversationDocumentModel, (conversation_id, document_id))
        if assoc is None:
            raise AssociationNotFoundError(
                f"Document '{document_id}' is not attached to conversation '{conversation_id}'."
            )

        db.delete(assoc)
        conversation.updated_at = datetime.now(timezone.utc)
        try:
            db.commit()
        except Exception:
            db.rollback()
            raise

    def get_conversation_messages(
        self,
        db: Session,
        conversation_id: str,
        skip: int = 0,
        limit: int = 50,
    ) -> Tuple[List[MessageModel], int]:
        """Retrieve paginated messages for a conversation in deterministic chronological order.

        Uses selectinload for citations to avoid N+1 queries.

        Args:
            db: Active SQLAlchemy database session.
            conversation_id: Unique conversation identifier.
            skip: Number of messages to skip.
            limit: Maximum number of messages to return.

        Returns:
            Tuple[List[MessageModel], int]: List of messages with citations and total count.

        Raises:
            ConversationNotFoundError: If conversation does not exist.
        """
        conversation = db.get(ConversationModel, conversation_id)
        if conversation is None:
            raise ConversationNotFoundError(
                f"Conversation '{conversation_id}' not found."
            )

        stmt = (
            select(MessageModel)
            .where(MessageModel.conversation_id == conversation_id)
            .options(selectinload(MessageModel.citations))
            .order_by(MessageModel.created_at.asc(), MessageModel.id.asc())
            .offset(skip)
            .limit(limit)
        )
        messages = list(db.scalars(stmt).all())
        total = (
            db.scalar(
                select(func.count(MessageModel.id)).where(
                    MessageModel.conversation_id == conversation_id
                )
            )
            or 0
        )
        return messages, total

    def get_recent_conversation_history(
        self,
        db: Session,
        conversation_id: str,
        limit: Optional[int] = None,
    ) -> List[ConversationTurn]:
        """Retrieve the most recent message turns for a conversation in chronological order.

        Uses the composite index `ix_messages_conversation_created` to perform an efficient
        backward scan (ORDER BY created_at DESC, id DESC LIMIT N), avoiding N+1 citation loads
        and table scans. The retrieved records are then reversed to restore chronological
        order (oldest to newest) for downstream conversational RAG context.

        Args:
            db: Active SQLAlchemy database session.
            conversation_id: Unique conversation identifier.
            limit: Maximum number of recent messages to return (defaults to CONVERSATION_HISTORY_LIMIT).

        Returns:
            List[ConversationTurn]: Chronologically ordered message turns.

        Raises:
            ConversationNotFoundError: If conversation does not exist.
            InvalidConversationDataError: If limit fails validation.
        """
        conversation = db.get(ConversationModel, conversation_id)
        if conversation is None:
            raise ConversationNotFoundError(
                f"Conversation '{conversation_id}' not found."
            )

        target_limit = limit if limit is not None else settings.CONVERSATION_HISTORY_LIMIT

        if isinstance(target_limit, bool) or not isinstance(target_limit, int) or target_limit < 1:
            raise InvalidConversationDataError(
                f"Invalid history limit '{target_limit}'. Limit must be an integer >= 1."
            )

        stmt = (
            select(MessageModel)
            .where(MessageModel.conversation_id == conversation_id)
            .order_by(MessageModel.created_at.desc(), MessageModel.id.desc())
            .limit(target_limit)
        )
        recent_desc = list(db.scalars(stmt).all())
        chronological_msgs = recent_desc[::-1]

        return [
            ConversationTurn(
                role=msg.role,
                content=msg.content,
                created_at=msg.created_at,
            )
            for msg in chronological_msgs
        ]

    def create_message(
        self,
        db: Session,
        conversation_id: str,
        role: str,
        content: str,
        insufficient_evidence: bool = False,
        retrieved_chunks_count: int = 0,
    ) -> MessageModel:
        """Create a message turn within a conversation.

        Args:
            db: Active SQLAlchemy database session.
            conversation_id: Unique conversation identifier.
            role: Author role ('user', 'assistant', or 'system').
            content: Text content of message.
            insufficient_evidence: Flag indicating whether retrieval evidence was insufficient.
            retrieved_chunks_count: Count of retrieved evidence chunks.

        Returns:
            MessageModel: Persisted message record.

        Raises:
            ConversationNotFoundError: If conversation does not exist.
            InvalidConversationDataError: If role or content validation fails.
        """
        conversation = db.get(ConversationModel, conversation_id)
        if conversation is None:
            raise ConversationNotFoundError(
                f"Conversation '{conversation_id}' not found."
            )

        if role not in ("user", "assistant", "system"):
            raise InvalidConversationDataError(
                f"Invalid message role '{role}'. Must be 'user', 'assistant', or 'system'."
            )

        if not isinstance(content, str) or not content.strip():
            raise InvalidConversationDataError("Message content cannot be empty.")

        if retrieved_chunks_count < 0:
            raise InvalidConversationDataError(
                "retrieved_chunks_count must be non-negative."
            )

        message = MessageModel(
            id=uuid.uuid4().hex,
            conversation_id=conversation_id,
            role=role,
            content=content.strip(),
            insufficient_evidence=bool(insufficient_evidence),
            retrieved_chunks_count=retrieved_chunks_count,
        )
        conversation.updated_at = datetime.now(timezone.utc)
        db.add(message)
        try:
            db.commit()
            db.refresh(message)
            return message
        except Exception:
            db.rollback()
            raise

    def create_citation(
        self,
        db: Session,
        message_id: str,
        document_id: str,
        source_id: str,
        document_name: str,
        page_number: int,
        chunk_id: str,
        excerpt: str,
    ) -> CitationModel:
        """Create a citation provenance record with strict conversation isolation.

        Enforces that:
        1. The message exists.
        2. The document exists.
        3. The message belongs to a conversation.
        4. The cited document is attached to that exact conversation via conversation_documents.

        Args:
            db: Active SQLAlchemy database session.
            message_id: Parent message identifier.
            document_id: Cited document identifier.
            source_id: Reference key (e.g. 'S1').
            document_name: Original name of cited document.
            page_number: 1-based page number.
            chunk_id: ChromaDB deterministic chunk identifier.
            excerpt: Passage excerpt.

        Returns:
            CitationModel: Persisted citation provenance record.

        Raises:
            InvalidConversationDataError: If validation or citation isolation fails.
            DocumentNotFoundError: If document does not exist.
        """
        message = db.get(MessageModel, message_id)
        if message is None:
            raise InvalidConversationDataError(
                f"Message '{message_id}' not found."
            )

        document = db.get(DocumentModel, document_id)
        if document is None:
            raise DocumentNotFoundError(
                f"Document '{document_id}' not found in document library."
            )

        if not message.conversation_id:
            raise InvalidConversationDataError(
                "Message does not belong to a valid conversation."
            )

        # Enforce strict citation isolation: document must be attached to the message's conversation
        assoc = db.get(ConversationDocumentModel, (message.conversation_id, document_id))
        if assoc is None:
            raise InvalidConversationDataError(
                f"Citation rejected: Document '{document_id}' is not attached to conversation '{message.conversation_id}'."
            )

        if page_number < 1:
            raise InvalidConversationDataError(
                f"Invalid page_number {page_number}. Page number must be >= 1."
            )

        if not source_id or not source_id.strip():
            raise InvalidConversationDataError("Citation source_id cannot be empty.")

        if not chunk_id or not chunk_id.strip():
            raise InvalidConversationDataError("Citation chunk_id cannot be empty.")

        if not excerpt or not excerpt.strip():
            raise InvalidConversationDataError("Citation excerpt cannot be empty.")

        doc_name = document_name.strip() if document_name and document_name.strip() else document.filename

        citation = CitationModel(
            id=uuid.uuid4().hex,
            message_id=message_id,
            document_id=document_id,
            source_id=source_id.strip(),
            document_name=doc_name,
            page_number=page_number,
            chunk_id=chunk_id.strip(),
            excerpt=excerpt.strip(),
        )
        db.add(citation)
        try:
            db.commit()
            db.refresh(citation)
            return citation
        except Exception:
            db.rollback()
            raise

    def persist_conversation_turn(
        self,
        db: Session,
        conversation_id: str,
        user_question: str,
        assistant_answer: str,
        citations: List[Any],
        insufficient_evidence: bool = False,
        retrieved_chunks_count: int = 0,
    ) -> Tuple[MessageModel, MessageModel, List[CitationModel]]:
        """Atomically persist a complete conversational turn in a single transaction.

        Acquires a row-level lock on the conversation (with_for_update), validates that all
        cited documents are still actively attached to this conversation, stages user and
        assistant messages with citations, and commits all entities together in exactly one
        atomic commit.

        Args:
            db: Active SQLAlchemy database session.
            conversation_id: Unique conversation identifier.
            user_question: User's question text.
            assistant_answer: Generated assistant answer text.
            citations: List of citation objects (e.g. CitationItem) supporting the assistant answer.
            insufficient_evidence: Flag indicating whether retrieval evidence was insufficient.
            retrieved_chunks_count: Count of evidence chunks retrieved for this turn.

        Returns:
            Tuple[MessageModel, MessageModel, List[CitationModel]]: Persisted user message,
                assistant message, and citation records.

        Raises:
            ConversationNotFoundError: If conversation does not exist.
            AttachmentChangedError: If any cited document was detached concurrently.
            InvalidConversationDataError: If validation constraints fail.
        """
        if not isinstance(user_question, str) or not user_question.strip():
            raise InvalidConversationDataError("User question cannot be empty.")

        if not isinstance(assistant_answer, str) or not assistant_answer.strip():
            raise InvalidConversationDataError("Assistant answer cannot be empty.")

        if retrieved_chunks_count < 0:
            raise InvalidConversationDataError("retrieved_chunks_count must be non-negative.")

        # 1. Acquire conversation-level database lock
        stmt = (
            select(ConversationModel)
            .where(ConversationModel.id == conversation_id)
            .with_for_update()
        )
        conversation = db.scalar(stmt)
        if conversation is None:
            raise ConversationNotFoundError(
                f"Conversation '{conversation_id}' not found."
            )

        # 2. Query currently attached documents under the acquired lock
        active_doc_ids = set(
            db.scalars(
                select(ConversationDocumentModel.document_id).where(
                    ConversationDocumentModel.conversation_id == conversation_id
                )
            ).all()
        )

        # 3. Pre-commit check: verify every cited document is still attached
        for cit in citations:
            doc_id = getattr(cit, "document_id", None)
            if not doc_id or not str(doc_id).strip():
                raise InvalidConversationDataError("Citation is missing required document_id.")
            cleaned_doc_id = str(doc_id).strip()
            if cleaned_doc_id not in active_doc_ids:
                db.rollback()
                raise AttachmentChangedError(
                    f"Document '{cleaned_doc_id}' was detached during answer generation."
                )

        # Monotonic timestamp generation for conversation turn messages
        last_created_at = db.scalar(
            select(func.max(MessageModel.created_at)).where(
                MessageModel.conversation_id == conversation_id
            )
        )
        now = datetime.now(timezone.utc)
        if last_created_at is not None:
            if last_created_at.tzinfo is None:
                last_created_at = last_created_at.replace(tzinfo=timezone.utc)
            if now <= last_created_at:
                now = last_created_at + timedelta(milliseconds=10)

        user_created_at = now
        assistant_created_at = user_created_at + timedelta(milliseconds=1)

        # 4. Construct user message turn
        user_message = MessageModel(
            id=uuid.uuid4().hex,
            conversation_id=conversation_id,
            role="user",
            content=user_question.strip(),
            insufficient_evidence=False,
            retrieved_chunks_count=0,
            created_at=user_created_at,
        )

        # 5. Construct assistant message turn
        assistant_message = MessageModel(
            id=uuid.uuid4().hex,
            conversation_id=conversation_id,
            role="assistant",
            content=assistant_answer.strip(),
            insufficient_evidence=bool(insufficient_evidence),
            retrieved_chunks_count=retrieved_chunks_count,
            created_at=assistant_created_at,
        )

        # 6. Construct citation records
        citation_models: List[CitationModel] = []
        for cit in citations:
            source_id = getattr(cit, "source_id", "S1")
            doc_name = getattr(cit, "document_name", "")
            page_num = getattr(cit, "page_number", 1)
            chunk_id = getattr(cit, "chunk_id", "")
            excerpt = getattr(cit, "excerpt", "")

            if page_num < 1:
                db.rollback()
                raise InvalidConversationDataError(f"Invalid page_number {page_num}.")

            if not source_id or not str(source_id).strip():
                db.rollback()
                raise InvalidConversationDataError("Citation source_id cannot be empty.")

            if not chunk_id or not str(chunk_id).strip():
                db.rollback()
                raise InvalidConversationDataError("Citation chunk_id cannot be empty.")

            cit_model = CitationModel(
                id=uuid.uuid4().hex,
                message_id=assistant_message.id,
                document_id=str(getattr(cit, "document_id")).strip(),
                source_id=str(source_id).strip(),
                document_name=str(doc_name).strip() if doc_name else "Document",
                page_number=int(page_num),
                chunk_id=str(chunk_id).strip(),
                excerpt=str(excerpt).strip() if excerpt else "",
            )
            citation_models.append(cit_model)

        # 7. Stage all entities and update conversation timestamp
        conversation.updated_at = datetime.now(timezone.utc)
        # Stage 3.2A: Automatic deterministic title generation on first turn if title is still the default
        # Preserves manually renamed or custom titles
        if conversation.title == DEFAULT_CONVERSATION_TITLE:
            conversation.title = generate_conversation_title(user_question)

        db.add(user_message)
        db.add(assistant_message)
        for c in citation_models:
            db.add(c)

        # 8. Single atomic commit
        try:
            db.commit()
            db.refresh(user_message)
            db.refresh(assistant_message)
            for c in citation_models:
                db.refresh(c)
            return user_message, assistant_message, citation_models
        except Exception:
            db.rollback()
            raise


# Default service instance provider
default_conversation_service: Optional[ConversationService] = None


def get_conversation_service() -> ConversationService:
    """FastAPI dependency provider for ConversationService."""
    global default_conversation_service
    if default_conversation_service is None:
        default_conversation_service = ConversationService()
    return default_conversation_service

