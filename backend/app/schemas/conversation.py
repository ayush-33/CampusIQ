"""Pydantic schemas for conversation management and study session history.

Defines request and response structures for conversations, messages,
citations, and attached document metadata.
"""

from datetime import datetime
from typing import Any, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ConversationCreate(BaseModel):
    """Schema for creating a new study session conversation."""

    title: Optional[str] = Field(
        default=None,
        max_length=255,
        description="Optional title for the conversation. Defaults to 'New Study Session'.",
    )

    @field_validator("title", mode="before")
    @classmethod
    def validate_title(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("Conversation title must be a string.")
        trimmed = v.strip()
        if not trimmed:
            raise ValueError("Conversation title cannot be empty or whitespace only.")
        if len(trimmed) > 255:
            raise ValueError("Conversation title cannot exceed 255 characters.")
        return trimmed


class ConversationUpdate(BaseModel):
    """Schema for updating an existing conversation's metadata.

    Differentiates between:
    - Omitted field: No modification.
    - Explicit null: Rejected (conversation title cannot be null).
    - Empty or whitespace-only: Rejected.
    - Valid non-empty string: Applied.
    """

    title: Optional[str] = Field(
        default=None,
        max_length=255,
        description="Updated conversation title. Cannot be null, empty, or whitespace only.",
    )

    @field_validator("title", mode="before")
    @classmethod
    def validate_title(cls, v: Any) -> str:
        if v is None:
            raise ValueError(
                "Conversation title cannot be null. Please provide a non-empty string or omit the field."
            )
        if not isinstance(v, str):
            raise ValueError("Conversation title must be a string.")
        trimmed = v.strip()
        if not trimmed:
            raise ValueError("Conversation title cannot be empty or whitespace only.")
        if len(trimmed) > 255:
            raise ValueError("Conversation title cannot exceed 255 characters.")
        return trimmed


class AttachedDocumentResponse(BaseModel):
    """Metadata for an academic document attached to a conversation."""

    model_config = ConfigDict(from_attributes=True)

    id: str = Field(..., description="Document identifier (32-hex UUID)")
    title: Optional[str] = Field(default=None, description="Document display title")
    filename: str = Field(..., description="Original filename")
    content_type: str = Field(..., description="MIME content type")
    file_size: int = Field(..., ge=0, description="Size in bytes")
    processing_status: str = Field(..., description="Extraction status")
    indexing_status: str = Field(..., description="Vector indexing status")
    total_pages: int = Field(..., ge=0, description="Total pages")
    total_chunks: int = Field(..., ge=0, description="Total chunks")
    sha256_hash: Optional[str] = Field(
        default=None, description="SHA-256 cryptographic digest of document content"
    )
    created_at: datetime = Field(..., description="Upload timestamp")


class ConversationSummary(BaseModel):
    """Lightweight conversation record for list displays and sidebars."""

    model_config = ConfigDict(from_attributes=True)

    id: str = Field(..., description="Conversation identifier")
    title: str = Field(..., description="Conversation title")
    created_at: datetime = Field(..., description="Creation timestamp")
    updated_at: datetime = Field(..., description="Last interaction timestamp")
    document_count: int = Field(default=0, ge=0, description="Count of attached documents")
    message_count: int = Field(default=0, ge=0, description="Count of messages in thread")


class ConversationDetail(BaseModel):
    """Full conversation details including attached document metadata."""

    model_config = ConfigDict(from_attributes=True)

    id: str = Field(..., description="Conversation identifier")
    title: str = Field(..., description="Conversation title")
    created_at: datetime = Field(..., description="Creation timestamp")
    updated_at: datetime = Field(..., description="Last interaction timestamp")
    document_count: int = Field(default=0, ge=0, description="Count of attached documents")
    message_count: int = Field(default=0, ge=0, description="Count of messages in thread")
    documents: List[AttachedDocumentResponse] = Field(
        default_factory=list,
        description="List of attached academic documents",
    )


class CitationResponse(BaseModel):
    """Academic citation provenance record associated with an assistant message."""

    model_config = ConfigDict(from_attributes=True)

    id: str = Field(..., description="Citation identifier")
    message_id: str = Field(..., description="Parent message identifier")
    document_id: str = Field(..., description="Cited document identifier")
    source_id: str = Field(..., description="In-text citation key (e.g. S1)")
    document_name: str = Field(..., description="Original name of cited document")
    page_number: int = Field(..., ge=1, description="1-based page number")
    chunk_id: str = Field(..., description="ChromaDB deterministic chunk ID")
    excerpt: str = Field(..., description="Evidence quote passage")
    created_at: datetime = Field(..., description="Creation timestamp")


class MessageResponse(BaseModel):
    """Individual conversational message turn with optional citation evidence."""

    model_config = ConfigDict(from_attributes=True)

    id: str = Field(..., description="Message identifier")
    conversation_id: str = Field(..., description="Parent conversation identifier")
    role: str = Field(..., description="Role: 'user', 'assistant', or 'system'")
    content: str = Field(..., description="Message text content")
    insufficient_evidence: bool = Field(
        default=False,
        description="Whether evidence was insufficient for assistant answers",
    )
    retrieved_chunks_count: int = Field(
        default=0,
        ge=0,
        description="Count of evidence chunks retrieved for this turn",
    )
    created_at: datetime = Field(..., description="Message timestamp")
    citations: List[CitationResponse] = Field(
        default_factory=list,
        description="Source citations supporting this message",
    )


class ConversationListResponse(BaseModel):
    """Envelope for paginated conversation lists."""

    conversations: List[ConversationSummary] = Field(default_factory=list)
    total: int = Field(..., ge=0)
    skip: int = Field(default=0, ge=0)
    limit: int = Field(default=20, ge=1)


class MessageListResponse(BaseModel):
    """Envelope for paginated conversation message threads."""

    messages: List[MessageResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)
    skip: int = Field(default=0, ge=0)
    limit: int = Field(default=50, ge=1)


class AttachDocumentRequest(BaseModel):
    """Request payload to associate an academic document with a conversation."""

    document_id: str = Field(
        ...,
        min_length=1,
        description="Unique identifier of document to attach",
    )


class ConversationTurn(BaseModel):
    """Clean representation of an individual message turn for conversational RAG.

    Decoupled from database ORM session state and citation metadata.
    """

    model_config = ConfigDict(from_attributes=True)

    role: str = Field(
        ...,
        description="Message author role ('user', 'assistant', or 'system')",
    )
    content: str = Field(
        ...,
        min_length=1,
        description="Text content of the conversation message",
    )
    created_at: Optional[datetime] = Field(
        default=None,
        description="Timestamp when the message was recorded",
    )

    @field_validator("role", mode="before")
    @classmethod
    def validate_role(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("Role must be a string.")
        cleaned = v.strip().lower()
        if cleaned not in ("user", "assistant", "system"):
            raise ValueError(
                f"Invalid role '{v}'. Must be 'user', 'assistant', or 'system'."
            )
        return cleaned

    @field_validator("content", mode="before")
    @classmethod
    def validate_content(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("Content must be a string.")
        trimmed = v.strip()
        if not trimmed:
            raise ValueError("Message content cannot be empty or whitespace only.")
        return trimmed


