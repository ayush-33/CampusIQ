"""Document Indexing Service.

Coordinates loading Phase 4 chunks, generating dense vector embeddings,
validating dimensionality and numerical integrity, and safely upserting records
into persistent ChromaDB with stale-vector pruning.
Decoupled from FastAPI request/response handling.
"""

import json
from pathlib import Path
from typing import List, Optional

from app.core.config import settings
from app.rag.embeddings import (
    BaseEmbeddingService,
    EmbeddingError,
    EmbeddingValidationError,
    get_embedding_service,
)
from app.rag.vectorstore import VectorStoreService, get_vector_store_service
from app.schemas.chunk import DocumentChunk
from app.schemas.indexing import IndexingSummary
from app.services.document_service import DocumentService, get_document_service


class IndexingError(Exception):
    """Base exception for document indexing operations."""
    pass


class DocumentNotProcessedError(IndexingError):
    """Raised when attempting to index a document that has not yet been processed into chunks."""
    pass


class InvalidChunkDataError(IndexingError):
    """Raised when persisted chunk data is missing, corrupted, empty, or fails schema validation."""
    pass


class DocumentIndexingService:
    """Orchestrates document vector embedding and persistent ChromaDB indexing."""

    def __init__(
        self,
        document_service: Optional[DocumentService] = None,
        embedding_service: Optional[BaseEmbeddingService] = None,
        vector_store_service: Optional[VectorStoreService] = None,
        chunks_dir: Optional[Path] = None,
    ) -> None:
        self.document_service = document_service or get_document_service()
        self.embedding_service = embedding_service or get_embedding_service()
        self.vector_store_service = vector_store_service or get_vector_store_service()
        self.chunks_dir = (chunks_dir or settings.CHUNKS_DIR).resolve()

    def _load_chunks(self, document_id: str) -> List[DocumentChunk]:
        """Loads and validates persisted Phase 4 chunks for a document.

        Args:
            document_id: Unique document identifier.

        Returns:
            List[DocumentChunk]: Validated list of chunks.

        Raises:
            DocumentNotProcessedError: If chunk JSON file does not exist.
            InvalidChunkDataError: If chunk data is invalid JSON, empty, or has ID mismatches.
        """
        chunk_file = (self.chunks_dir / f"{document_id}.json").resolve()

        # Prevent path traversal
        if chunk_file.parent != self.chunks_dir:
            raise InvalidChunkDataError(f"Security violation: invalid chunk path for document '{document_id}'.")

        if not chunk_file.exists():
            raise DocumentNotProcessedError(
                f"Document '{document_id}' has not been processed yet. "
                "Please process the document first before indexing."
            )

        try:
            with open(chunk_file, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
        except Exception as exc:
            raise InvalidChunkDataError(
                f"Chunk data for document '{document_id}' is corrupted or contains invalid JSON."
            ) from exc

        if not isinstance(raw_data, list):
            raise InvalidChunkDataError(f"Chunk file for document '{document_id}' does not contain a list.")

        if len(raw_data) == 0:
            raise InvalidChunkDataError(
                f"Document '{document_id}' contains no extractable chunks for indexing."
            )

        chunks: List[DocumentChunk] = []
        for idx, item in enumerate(raw_data):
            try:
                chunk = DocumentChunk(**item)
            except Exception as exc:
                raise InvalidChunkDataError(
                    f"Chunk at index {idx} failed schema validation for document '{document_id}'."
                ) from exc

            if chunk.document_id != document_id:
                raise InvalidChunkDataError(
                    f"Chunk document_id mismatch at index {idx}: expected '{document_id}', got '{chunk.document_id}'."
                )

            chunks.append(chunk)

        return chunks

    def index_document(self, document_id: str) -> IndexingSummary:
        """Embeds and indexes an uploaded, processed document's chunks into ChromaDB.

        Execution sequence:
        1. Confirms the document exists in DocumentService manifest.
        2. Loads and validates Phase 4 chunk JSON.
        3. Generates and mathematically validates vector embeddings for all chunks.
        4. Queries ChromaDB for existing chunk IDs for this document.
        5. Upserts new vectors using deterministic chunk IDs in-place.
        6. Prunes any stale chunk IDs from previous indexing runs.

        Args:
            document_id: Unique document identifier.

        Returns:
            IndexingSummary: Summary statistics of the indexing operation.

        Raises:
            DocumentNotFoundError: If document is not in the manifest.
            DocumentNotProcessedError: If chunk file does not exist.
            InvalidChunkDataError: If chunk JSON is corrupt, empty, or invalid.
            EmbeddingError: If embedding generation or validation fails.
            VectorStoreError: If ChromaDB persistence fails.
        """
        # 1. Verify document exists in manifest and retrieve metadata
        record = self.document_service.get_document_record(document_id)
        document_name = record.get("filename", f"{document_id}.pdf")

        # 2. Load and validate persisted Phase 4 chunks
        chunks = self._load_chunks(document_id)

        # 3. Generate embeddings for chunk text
        texts = [c.text for c in chunks]
        embeddings = self.embedding_service.embed_texts(texts)

        # 4. Validate embedding count and dimension against chunks
        if len(embeddings) != len(chunks):
            raise EmbeddingValidationError(
                f"Embedding count ({len(embeddings)}) does not match chunk count ({len(chunks)})."
            )

        # 5. Prepare vector store payloads
        chunk_ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "document_id": c.document_id,
                "document_name": c.document_name,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "char_count": c.char_count,
            }
            for c in chunks
        ]

        # 6. Safe re-indexing:
        # Query existing IDs for this document before modifying ChromaDB
        existing_ids = set(self.vector_store_service.get_document_chunk_ids(document_id))

        # Upsert the new vectors (in-place replacement for matching deterministic chunk IDs)
        self.vector_store_service.upsert_vectors(
            chunk_ids=chunk_ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        # Identify and remove any stale IDs from a previous indexing run
        new_ids = set(chunk_ids)
        stale_ids = list(existing_ids - new_ids)
        if stale_ids:
            self.vector_store_service.delete_vectors_by_ids(stale_ids)

        model_name = getattr(self.embedding_service, "model_name", settings.EMBEDDING_MODEL_NAME)

        return IndexingSummary(
            document_id=document_id,
            document_name=document_name,
            chunks_indexed=len(chunks),
            embedding_model=model_name,
            embedding_dimension=self.embedding_service.dimension,
            collection_name=self.vector_store_service.collection_name,
        )


# Global default service instance for FastAPI dependency injection
default_indexing_service: Optional[DocumentIndexingService] = None


def get_document_indexing_service() -> DocumentIndexingService:
    """FastAPI dependency provider for DocumentIndexingService."""
    global default_indexing_service
    if default_indexing_service is None:
        default_indexing_service = DocumentIndexingService()
    return default_indexing_service
