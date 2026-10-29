"""Semantic Retrieval Service.

Coordinates query embedding generation, document filter verification,
vector-store nearest-neighbor querying, and result transformation with
strict academic source provenance and geometric similarity calculation.
Decoupled from FastAPI HTTP concerns and LLM answer generation.
"""

from typing import List, Optional
from app.rag.embeddings import (
    BaseEmbeddingService,
    get_embedding_service,
)
from app.rag.vectorstore import (
    VectorStoreService,
    get_vector_store_service,
)
from app.schemas.retrieval import SearchResponse, SearchResultItem
from app.services.document_service import (
    DocumentNotFoundError,
    DocumentService,
    get_document_service,
)


class RetrievalError(Exception):
    """Base exception for retrieval operations."""
    pass


class QueryValidationError(RetrievalError):
    """Raised when query text or retrieval parameters fail validation."""
    pass


class RetrievedDataValidationError(RetrievalError):
    """Raised when retrieved vector records fail schema or metadata validation."""
    pass


class RetrievalService:
    """Orchestrates query vectorization and semantic context retrieval."""

    def __init__(
        self,
        embedding_service: Optional[BaseEmbeddingService] = None,
        vector_store_service: Optional[VectorStoreService] = None,
        document_service: Optional[DocumentService] = None,
    ) -> None:
        self.embedding_service = embedding_service or get_embedding_service()
        self.vector_store_service = vector_store_service or get_vector_store_service()
        self.document_service = document_service or get_document_service()

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: Optional[str] = None,
    ) -> SearchResponse:
        """Retrieves top-k relevant document chunks for a natural-language query.

        Execution workflow:
        1. Validates and normalizes query, top_k, and document_id parameters.
        2. If document_id is supplied, verifies document existence in the manifest.
        3. Encodes the query into a normalized 384-d vector via EmbeddingService.
        4. Queries VectorStoreService using cosine distance.
        5. Validates retrieved metadata and converts cosine distance to a bounded
           geometric similarity score: max(0.0, min(1.0, 1.0 - distance)).
        6. Preserves the retrieved ranking order and returns a structured SearchResponse.

        Args:
            query: Natural-language search string (1 to 1000 characters).
            top_k: Maximum number of nearest neighbors to retrieve (1 to 50, default: 5).
            document_id: Optional document ID to restrict search scope.

        Returns:
            SearchResponse: Ranked relevant chunks with academic provenance metadata.

        Raises:
            QueryValidationError: If inputs fail validation constraints.
            DocumentNotFoundError: If the specified document_id does not exist in the manifest.
            EmbeddingError: If query embedding generation or validation fails.
            VectorStoreError: If ChromaDB query fails.
            RetrievedDataValidationError: If retrieved records contain corrupt/missing metadata.
        """
        # 1. Parameter validation & normalization
        if not isinstance(query, str) or not query.strip():
            raise QueryValidationError("Query cannot be empty or whitespace only.")

        cleaned_query = query.strip()
        if len(cleaned_query) > 1000:
            raise QueryValidationError("Query exceeds maximum allowed length of 1000 characters.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1 or top_k > 50:
            raise QueryValidationError(f"top_k must be an integer between 1 and 50, got {top_k}.")

        cleaned_doc_id: Optional[str] = None
        if document_id is not None:
            if not isinstance(document_id, str) or not document_id.strip():
                raise QueryValidationError("document_id must be a non-empty string when provided.")
            cleaned_doc_id = document_id.strip()

            # 2. Check document existence in DocumentService (raises DocumentNotFoundError if missing)
            self.document_service.get_document_record(cleaned_doc_id)

        # 3. Vectorize query using the established embedding service
        query_embedding = self.embedding_service.embed_query(cleaned_query)

        # 4. Perform nearest-neighbor vector search in ChromaDB
        raw_results = self.vector_store_service.query_vectors(
            query_embedding=query_embedding,
            top_k=top_k,
            document_id=cleaned_doc_id,
        )

        # 5. Transform and validate retrieved records preserving ranking order
        results: List[SearchResultItem] = []
        for record in raw_results:
            chunk_id = record.get("chunk_id")
            text = record.get("text", "")
            meta = record.get("metadata") or {}
            raw_dist = float(record.get("distance", 0.0))

            doc_id = meta.get("document_id")
            doc_name = meta.get("document_name")
            page_num = meta.get("page_number")
            chunk_idx = meta.get("chunk_index")

            if not chunk_id or not doc_id or not doc_name or page_num is None or chunk_idx is None:
                raise RetrievedDataValidationError(
                    f"Retrieved chunk record '{chunk_id}' is missing required academic metadata."
                )

            # Cosine distance to geometric similarity calculation:
            # ChromaDB cosine distance d = 1 - cos(theta). For normalized embeddings, cos(theta) in [-1, 1].
            # Geometric proximity score: 1.0 - distance, bounded to [0.0, 1.0].
            # NOTE: This represents linear directional proximity, NOT a probabilistic confidence.
            similarity = max(0.0, min(1.0, 1.0 - raw_dist))

            results.append(
                SearchResultItem(
                    chunk_id=str(chunk_id),
                    document_id=str(doc_id),
                    document_name=str(doc_name),
                    page_number=int(page_num),
                    chunk_index=int(chunk_idx),
                    text=str(text),
                    distance=round(raw_dist, 4),
                    similarity=round(similarity, 4),
                )
            )

        return SearchResponse(
            query=cleaned_query,
            results_count=len(results),
            results=results,
        )


# Global default service instance for FastAPI dependency injection
default_retrieval_service: Optional[RetrievalService] = None


def get_retrieval_service() -> RetrievalService:
    """FastAPI dependency provider for RetrievalService."""
    global default_retrieval_service
    if default_retrieval_service is None:
        default_retrieval_service = RetrievalService()
    return default_retrieval_service
