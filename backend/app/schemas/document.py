"""Pydantic schemas for document upload, listing, and deletion responses.

These schemas define the external contract for document management.
Internal details like storage paths or generated disk filenames are never exposed.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Public metadata representation of an uploaded academic document."""

    id: str = Field(..., description="Unique identifier for the document")
    filename: str = Field(..., description="Original name of the uploaded PDF")
    content_type: str = Field(..., description="MIME content type (e.g. application/pdf)")
    size_bytes: int = Field(..., ge=0, description="Size of the saved file in bytes")
    uploaded_at: str = Field(..., description="ISO 8601 UTC upload timestamp")
    sha256_hash: Optional[str] = Field(
        default=None, description="SHA-256 cryptographic digest of document content"
    )
    indexing_status: Optional[str] = Field(
        default=None, description="Vector indexing status (e.g. 'completed', 'pending')"
    )


class DocumentUploadResponse(BaseModel):
    """Response returned upon successful document upload."""

    message: str = Field(..., description="Status message")
    document: DocumentMetadata = Field(..., description="Metadata of the uploaded document")


class DocumentListResponse(BaseModel):
    """Response returned when listing indexed documents."""

    documents: List[DocumentMetadata] = Field(
        default_factory=list, description="List of uploaded document records"
    )
    total: int = Field(..., ge=0, description="Total count of documents stored")


class DocumentDeleteResponse(BaseModel):
    """Response returned upon successful document deletion."""

    message: str = Field(..., description="Status message")
    document_id: str = Field(..., description="ID of the deleted document")
