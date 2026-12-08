"""Schemas for semantic search and chunk retrieval operations."""

from typing import Any, List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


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
        description="Optional document ID to restrict search scope to a single document (backward compatibility)",
    )
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of document IDs to restrict search scope to selected documents",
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
            if not isinstance(v, str):
                raise ValueError("document_id must be a string when provided.")
            trimmed = v.strip()
            if not trimmed:
                raise ValueError("document_id cannot be empty or whitespace only when provided.")
            return trimmed
        return None

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(cls, v: Optional[List[Any]]) -> Optional[List[str]]:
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
    def harmonize_document_ids(self) -> "SearchRequest":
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
