"""Schemas for PDF text extraction and chunking data structures."""

from pydantic import BaseModel, Field


class ExtractedPage(BaseModel):
    """Represents text extracted from a single PDF page."""

    page_number: int = Field(..., ge=1, description="1-based page number")
    text: str = Field(..., description="Extracted and cleaned page text")
    char_count: int = Field(..., ge=0, description="Character count of extracted text")


class DocumentChunk(BaseModel):
    """Represents a discrete text chunk with verifiable document and page provenance."""

    chunk_id: str = Field(..., description="Deterministic unique identifier for the chunk")
    document_id: str = Field(..., description="Parent document identifier")
    document_name: str = Field(..., description="Original name of the source PDF")
    page_number: int = Field(..., ge=1, description="1-based page number where this chunk originates")
    chunk_index: int = Field(..., ge=0, description="0-based sequential chunk counter across the document")
    text: str = Field(..., description="Chunk text content")
    char_count: int = Field(..., ge=0, description="Character count of the chunk")


class ProcessingSummary(BaseModel):
    """Summary of extraction and chunking execution for a document."""

    message: str = Field(default="Document processed successfully", description="Status message")
    document_id: str = Field(..., description="Document identifier")
    document_name: str = Field(..., description="Original filename")
    total_pages: int = Field(..., ge=0, description="Total pages inspected")
    total_chunks: int = Field(..., ge=0, description="Total chunks generated")
    total_characters: int = Field(..., ge=0, description="Total extractable characters processed")
