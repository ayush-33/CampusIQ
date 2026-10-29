"""Schemas for document vector indexing operations."""

from pydantic import BaseModel, Field


class IndexingSummary(BaseModel):
    """Summary of vector indexing execution for a document."""

    message: str = Field(default="Document indexed successfully", description="Status message")
    document_id: str = Field(..., description="Unique document identifier")
    document_name: str = Field(..., description="Original filename of the indexed document")
    chunks_indexed: int = Field(..., ge=0, description="Total chunks embedded and stored in vector database")
    embedding_model: str = Field(..., description="Name or identifier of the embedding model used")
    embedding_dimension: int = Field(..., ge=1, description="Dimensionality of the generated vector embeddings")
    collection_name: str = Field(..., description="ChromaDB collection where vectors are stored")
