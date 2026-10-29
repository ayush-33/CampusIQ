"""Schemas for grounded question answering, citations, and evidence provenance."""

from typing import Any, List, Optional
from pydantic import BaseModel, Field, field_validator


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
    document_id: Optional[str] = Field(
        default=None,
        description="Optional document ID to restrict answering scope to a single document",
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
