"""Schemas for semantic search and chunk retrieval operations."""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class SearchRequest(BaseModel):
    """Request model for semantic vector search."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Natural-language question or search query",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum number of relevant chunks to retrieve",
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Optional document ID to restrict search scope to a single document",
    )

    @field_validator("query")
    @classmethod
    def validate_query_not_empty(cls, v: str) -> str:
        trimmed = v.strip()
        if not trimmed:
            raise ValueError("Query cannot be empty or whitespace only.")
        return trimmed

    @field_validator("document_id")
    @classmethod
    def validate_document_id(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            trimmed = v.strip()
            if not trimmed:
                raise ValueError("document_id cannot be empty or whitespace only when provided.")
            return trimmed
        return None


class SearchResultItem(BaseModel):
    """Represents a retrieved document chunk with academic source provenance and similarity scores."""

    chunk_id: str = Field(..., description="Deterministic chunk identifier")
    document_id: str = Field(..., description="Unique parent document identifier")
    document_name: str = Field(..., description="Original PDF filename")
    page_number: int = Field(..., ge=1, description="1-based page number where the chunk originates")
    chunk_index: int = Field(..., ge=0, description="0-based sequential chunk counter across the document")
    text: str = Field(..., description="Retrieved chunk text passage")
    distance: float = Field(..., ge=0.0, description="Raw ChromaDB cosine distance (0.0 = identical direction)")
    similarity: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Geometric similarity score derived from cosine distance: max(0.0, min(1.0, 1.0 - distance))",
    )


class SearchResponse(BaseModel):
    """Response model for semantic vector search containing ranked relevant chunks."""

    query: str = Field(..., description="Original submitted query text")
    results_count: int = Field(..., ge=0, description="Number of passages retrieved")
    results: List[SearchResultItem] = Field(
        default_factory=list,
        description="Ranked list of retrieved chunks ordered by highest similarity",
    )
