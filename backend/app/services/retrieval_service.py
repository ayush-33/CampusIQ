"""Semantic Retrieval Service.

Coordinates query embedding generation, document filter verification,
vector-store nearest-neighbor querying, and result transformation with
strict academic source provenance and geometric similarity calculation.
Supports single-document, multi-document balanced allocation with global
relevance fallback, and collection-wide retrieval modes.
Decoupled from FastAPI HTTP concerns and LLM answer generation.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Set

from app.core.config import settings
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
        document_ids: Optional[Sequence[str]] = None,
    ) -> SearchResponse:
        """Retrieves top-k relevant document chunks for a natural-language query.

        Execution workflow:
        1. Validates and normalizes query, top_k, and document scoping parameters.
        2. Harmonizes single and multiple document filters into target document IDs.
        3. If target document IDs are supplied, verifies each document's existence in the manifest.
        4. Encodes the query into a normalized vector via EmbeddingService.
        5. Performs retrieval:
           - Multi-document mode (len > 1): Balanced per-document allocation with global
             relevance fallback pool and similarity threshold filtering.
           - Single-document mode (len == 1): Filtered scoped retrieval on that document.
           - All-documents mode (None / empty): Collection-wide vector search.
        6. Converts cosine distance to geometric similarity: max(0.0, min(1.0, 1.0 - distance)).
        7. Filters candidates below RETRIEVAL_MIN_SIMILARITY and deduplicates by chunk ID.
        8. Preserves the retrieved ranking order and returns a structured SearchResponse.

        Args:
            query: Natural-language search string (1 to 1000 characters).
            top_k: Maximum number of nearest neighbors to retrieve (1 to 50, default: 5).
            document_id: Optional single document ID to restrict search scope (backward compatibility).
            document_ids: Optional sequence of document IDs for multi-document retrieval.

        Returns:
            SearchResponse: Ranked relevant chunks with academic provenance metadata.

        Raises:
            QueryValidationError: If inputs fail validation constraints.
            DocumentNotFoundError: If any specified document ID does not exist in the manifest.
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

        # 2. Harmonize target document IDs
        target_doc_ids: Optional[List[str]] = None
        if document_ids is not None:
            if not isinstance(document_ids, (list, tuple)):
                raise QueryValidationError("document_ids must be a list of non-empty strings.")
            cleaned_ids: List[str] = []
            for d in document_ids:
                if not isinstance(d, str) or not d.strip():
                    raise QueryValidationError("document_ids elements must be non-empty strings.")
                val = d.strip()
                if val not in cleaned_ids:
                    cleaned_ids.append(val)
            if cleaned_ids:
                target_doc_ids = cleaned_ids

        if document_id is not None:
            if not isinstance(document_id, str) or not document_id.strip():
                raise QueryValidationError("document_id must be a non-empty string when provided.")
            single_doc = document_id.strip()
            if target_doc_ids is None:
                target_doc_ids = [single_doc]
            elif single_doc not in target_doc_ids:
                target_doc_ids.append(single_doc)

        # 3. Check document existence in DocumentService (raises DocumentNotFoundError if missing)
        if target_doc_ids:
            for doc_id in target_doc_ids:
                self.document_service.get_document_record(doc_id)

        # 4. Vectorize query using the established embedding service
        query_embedding = self.embedding_service.embed_query(cleaned_query)

        def _parse_record(record: Dict[str, Any]) -> SearchResultItem:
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

            return SearchResultItem(
                chunk_id=str(chunk_id),
                document_id=str(doc_id),
                document_name=str(doc_name),
                page_number=int(page_num),
                chunk_index=int(chunk_idx),
                text=str(text),
                distance=round(raw_dist, 4),
                similarity=round(similarity, 4),
            )

        # 5. Multi-document balanced retrieval with global fallback
        if target_doc_ids and len(target_doc_ids) > 1:
            initial_quota = max(1, math.floor(top_k / len(target_doc_ids)))
            allocated_results: List[SearchResultItem] = []
            fallback_pool: List[SearchResultItem] = []
            seen_chunk_ids: Set[str] = set()

            for doc_id in target_doc_ids:
                doc_raw = self.vector_store_service.query_vectors(
                    query_embedding=query_embedding,
                    top_k=top_k,
                    document_id=doc_id,
                )
                doc_candidates: List[SearchResultItem] = []
                for rec in doc_raw:
                    item = _parse_record(rec)
                    if item.similarity >= settings.RETRIEVAL_MIN_SIMILARITY:
                        doc_candidates.append(item)

                # Allocate up to initial_quota relevant chunks
                quota_count = 0
                for cand in doc_candidates:
                    if cand.chunk_id in seen_chunk_ids:
                        continue
                    if quota_count < initial_quota:
                        allocated_results.append(cand)
                        seen_chunk_ids.add(cand.chunk_id)
                        quota_count += 1
                    else:
                        fallback_pool.append(cand)

            # Global relevance fallback for remaining slots
            remaining_slots = top_k - len(allocated_results)
            if remaining_slots > 0 and fallback_pool:
                fallback_pool.sort(key=lambda x: (x.distance, -x.similarity))
                for cand in fallback_pool:
                    if cand.chunk_id not in seen_chunk_ids:
                        allocated_results.append(cand)
                        seen_chunk_ids.add(cand.chunk_id)
                        remaining_slots -= 1
                        if remaining_slots == 0:
                            break

            # Sort final results by distance ascending (similarity descending) and cap to top_k
            allocated_results.sort(key=lambda x: (x.distance, -x.similarity))
            final_results = allocated_results[:top_k]

            return SearchResponse(
                query=cleaned_query,
                results_count=len(final_results),
                results=final_results,
            )

        # 6. Single-document or All-documents retrieval
        single_doc_filter = target_doc_ids[0] if target_doc_ids else None
        raw_results = self.vector_store_service.query_vectors(
            query_embedding=query_embedding,
            top_k=top_k,
            document_id=single_doc_filter,
        )

        results: List[SearchResultItem] = []
        seen_ids: Set[str] = set()
        for record in raw_results:
            item = _parse_record(record)
            if item.similarity < settings.RETRIEVAL_MIN_SIMILARITY:
                continue
            if item.chunk_id not in seen_ids:
                seen_ids.add(item.chunk_id)
                results.append(item)
            if len(results) >= top_k:
                break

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
