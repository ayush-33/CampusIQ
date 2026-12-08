"""Schemas for grounded question answering, citations, and evidence provenance."""

from typing import Any, List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


VALID_ANSWER_MODES = ("strict_document", "document_plus_explanation", "general_tutor")
DEFAULT_ANSWER_MODE = "document_plus_explanation"


class AskRequest(BaseModel):
    """Request model for asking questions against indexed academic documents."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Student's natural-language academic question",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of relevant chunks to retrieve as context (1 to 10)",
    )
    answer_mode: Optional[str] = Field(
        default=DEFAULT_ANSWER_MODE,
        description="Answering mode: 'strict_document', 'document_plus_explanation', or 'general_tutor'",
    )
    conversation_id: Optional[str] = Field(
        default=None,
        description="Optional conversation session ID to scope retrieval and persist message history",
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Optional document ID to restrict answering scope to a single document (backward compatibility)",
    )
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of document IDs to restrict answering scope to selected documents",
    )

    @field_validator("question", mode="before")
    @classmethod
    def validate_question_not_empty(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("Question must be a string.")
        trimmed = v.strip()
        if not trimmed:
            raise ValueError("Question cannot be empty or whitespace only.")
        if len(trimmed) > 1000:
            raise ValueError("Question cannot exceed 1000 characters.")
        return trimmed

    @field_validator("top_k", mode="before")
    @classmethod
    def validate_top_k_type(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("top_k must be an integer, not a boolean.")
        return v

    @field_validator("answer_mode", mode="before")
    @classmethod
    def validate_answer_mode(cls, v: Any) -> str:
        if v is None:
            return DEFAULT_ANSWER_MODE
        if not isinstance(v, str):
            raise ValueError(f"answer_mode must be a string, got {type(v).__name__}.")
        trimmed = v.strip().lower()
        if not trimmed:
            return DEFAULT_ANSWER_MODE
        if trimmed not in VALID_ANSWER_MODES:
            raise ValueError(
                f"Invalid answer_mode '{v}'. Allowed modes are: {', '.join(VALID_ANSWER_MODES)}."
            )
        return trimmed

    @field_validator("conversation_id", mode="before")
    @classmethod
    def validate_conversation_id(cls, v: Any) -> Optional[str]:
        if v is not None:
            if not isinstance(v, str):
                raise ValueError("conversation_id must be a string when provided.")
            trimmed = v.strip()
            if not trimmed:
                raise ValueError("conversation_id cannot be empty or whitespace only when provided.")
            return trimmed
        return None

    @field_validator("document_id", mode="before")
    @classmethod
    def validate_document_id(cls, v: Any) -> Optional[str]:
        if v is not None:
            if not isinstance(v, str):
                raise ValueError("document_id must be a string when provided.")
            trimmed = v.strip()
            if not trimmed:
                raise ValueError("document_id cannot be empty or whitespace only when provided.")
            return trimmed
        return None

    @field_validator("document_ids", mode="before")
    @classmethod
    def validate_document_ids(cls, v: Any) -> Optional[List[str]]:
        if v is not None:
            if not isinstance(v, list):
                raise ValueError("document_ids must be a list of strings when provided.")
            cleaned: List[str] = []
            for idx, item in enumerate(v):
                if not isinstance(item, str) or isinstance(item, bool):
                    raise ValueError(f"document_ids[{idx}] must be a non-empty string, got {type(item).__name__}.")
                trimmed = item.strip()
                if not trimmed:
                    raise ValueError(f"document_ids[{idx}] cannot be empty or whitespace only.")
                if trimmed not in cleaned:
                    cleaned.append(trimmed)
            return cleaned if cleaned else None
        return None

    @model_validator(mode="after")
    def harmonize_document_ids(self) -> "AskRequest":
        """Harmonizes document_id and document_ids for seamless backward compatibility."""
        ids: List[str] = []
        if self.document_ids:
            for item in self.document_ids:
                if item not in ids:
                    ids.append(item)
        if self.document_id and self.document_id not in ids:
            ids.append(self.document_id)

        if ids:
            self.document_ids = ids
            if len(ids) == 1 and not self.document_id:
                self.document_id = ids[0]
        else:
            self.document_ids = None
            self.document_id = None
        return self


class CitationItem(BaseModel):
    """Represents a validated academic source citation supporting an answer claim."""

    source_id: str = Field(..., description="Source label identifier in the answer (e.g. 'S1', 'S2')")
    document_id: str = Field(..., description="Unique document identifier from trusted index")
    document_name: str = Field(..., description="Original filename of the cited PDF document")
    page_number: int = Field(..., ge=1, description="1-based page number where the evidence originates")
    chunk_id: str = Field(..., description="Deterministic chunk identifier from vector store")
    excerpt: str = Field(
        ...,
        max_length=200,
        description="Passage excerpt from the trusted chunk text (maximum 200 characters)",
    )


class AskResponse(BaseModel):
    """Response model for grounded academic question answering."""

    question: str = Field(..., description="Original submitted question")
    answer: str = Field(..., description="Generated answer text grounded in academic evidence")
    citations: List[CitationItem] = Field(
        default_factory=list,
        description="Validated citation records mapped from trusted retrieved evidence",
    )
    retrieved_chunks_count: int = Field(
        ...,
        ge=0,
        description="Number of evidence chunks retrieved from the vector store",
    )
    insufficient_evidence: bool = Field(
        default=False,
        description="True if the retrieved evidence was insufficient to answer the question",
    )
    conversation_id: Optional[str] = Field(
        default=None,
        description="Active conversation session ID if question was asked within a conversation",
    )
    user_message_id: Optional[str] = Field(
        default=None,
        description="Persisted user question message ID in PostgreSQL",
    )
    assistant_message_id: Optional[str] = Field(
        default=None,
        description="Persisted assistant answer message ID in PostgreSQL",
    )
    answer_mode: Optional[str] = Field(
        default=DEFAULT_ANSWER_MODE,
        description="The answer mode used for generation",
    )
