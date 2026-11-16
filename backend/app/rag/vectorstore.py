"""Persistent ChromaDB Vector Store Integration.

Manages persistent ChromaDB client initialization, collection lifecycle,
input validation, batch upserts, ID retrieval, and document-scoped deletion.
Fully decoupled from FastAPI HTTP concerns and PDF extraction.
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import chromadb
from app.core.config import settings


class VectorStoreError(Exception):
    """Base exception for vector store operations."""
    pass


class CollectionInitializationError(VectorStoreError):
    """Raised when the persistent collection fails to initialize."""
    pass


class VectorPersistenceError(VectorStoreError):
    """Raised when a ChromaDB read, write, or delete operation fails."""
    pass


class VectorValidationError(VectorStoreError):
    """Raised when caller inputs fail validation (mismatched lengths, wrong dimensions, non-finite values, or invalid metadata)."""
    pass


class VectorStoreService:
    """Manages persistent ChromaDB vector storage and document chunk records."""

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        collection_name: Optional[str] = None,
        dimension: Optional[int] = None,
    ) -> None:
        self.persist_dir = (persist_dir or settings.CHROMA_PERSIST_DIR).resolve()
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        self.dimension = dimension if dimension is not None else settings.EMBEDDING_DIMENSION
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None

    def _get_collection(self):
        """Initializes and returns the persistent ChromaDB collection.

        Uses cosine similarity ('hnsw:space': 'cosine') as the vector distance metric.

        Raises:
            CollectionInitializationError: If the client or collection fails to initialize.
        """
        if self._collection is None:
            try:
                self.persist_dir.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(path=str(self.persist_dir))
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception as exc:
                raise CollectionInitializationError(
                    f"Failed to initialize ChromaDB collection '{self.collection_name}'."
                ) from exc
        return self._collection

    def _validate_upsert_inputs(
        self,
        chunk_ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        """Validates input batch consistency, dimensionality, finite floats, and scalar metadata.

        Raises:
            VectorValidationError: If any batch parameter fails validation.
        """
        batch_len = len(chunk_ids)
        if not (
            len(embeddings) == batch_len
            and len(documents) == batch_len
            and len(metadatas) == batch_len
        ):
            raise VectorValidationError(
                f"Batch length mismatch: chunk_ids ({len(chunk_ids)}), "
                f"embeddings ({len(embeddings)}), documents ({len(documents)}), "
                f"metadatas ({len(metadatas)})."
            )

        for i in range(batch_len):
            cid = chunk_ids[i]
            if not isinstance(cid, str) or not cid.strip():
                raise VectorValidationError(f"Invalid chunk ID at index {i}: must be a non-empty string.")

            emb = embeddings[i]
            if not isinstance(emb, list) or len(emb) != self.dimension:
                actual_dim = len(emb) if isinstance(emb, list) else type(emb)
                raise VectorValidationError(
                    f"Embedding at index {i} has dimension {actual_dim}, expected {self.dimension}."
                )

            for val_idx, val in enumerate(emb):
                if not isinstance(val, (int, float)) or not math.isfinite(val):
                    raise VectorValidationError(
                        f"Non-finite value ({val}) in embedding at index {i}, dimension {val_idx}."
                    )

            doc = documents[i]
            if not isinstance(doc, str):
                raise VectorValidationError(f"Document text at index {i} must be a string.")

            meta = metadatas[i]
            if not isinstance(meta, dict):
                raise VectorValidationError(f"Metadata at index {i} must be a dictionary.")

            if "document_id" not in meta or not str(meta["document_id"]).strip():
                raise VectorValidationError(f"Metadata at index {i} is missing required 'document_id'.")

            for k, v in meta.items():
                if not isinstance(v, (str, int, float, bool)):
                    raise VectorValidationError(
                        f"Metadata key '{k}' at index {i} has unsupported type {type(v).__name__}. "
                        "ChromaDB requires flat scalar metadata (str, int, float, bool)."
                    )

    def upsert_vectors(
        self,
        chunk_ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        """Upserts records into ChromaDB using caller-provided deterministic chunk IDs.

        Existing records with matching IDs are updated in-place.

        Args:
            chunk_ids: Deterministic chunk identifiers.
            embeddings: Dense vector embeddings.
            documents: Raw chunk text content.
            metadatas: Scalar metadata dictionaries.

        Raises:
            VectorValidationError: If inputs are malformed.
            VectorPersistenceError: If ChromaDB fails to persist the vectors.
        """
        if not chunk_ids:
            return

        self._validate_upsert_inputs(chunk_ids, embeddings, documents, metadatas)
        collection = self._get_collection()

        try:
            collection.upsert(
                ids=chunk_ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorPersistenceError("Failed to persist vector records to database.") from exc

    def get_document_chunk_ids(self, document_id: str) -> List[str]:
        """Retrieves all chunk IDs currently stored in ChromaDB for a given document.

        Args:
            document_id: Unique document identifier.

        Returns:
            List[str]: List of stored chunk IDs (empty list if document is unindexed).

        Raises:
            VectorPersistenceError: If reading from ChromaDB fails.
        """
        if not document_id or not document_id.strip():
            return []

        collection = self._get_collection()
        try:
            results = collection.get(
                where={"document_id": document_id},
                include=[],
            )
            return results.get("ids", [])
        except Exception as exc:
            raise VectorPersistenceError(
                f"Failed to retrieve chunk IDs for document '{document_id}'."
            ) from exc

    def delete_vectors_by_ids(self, chunk_ids: List[str]) -> None:
        """Deletes specific vector records by ID.

        Args:
            chunk_ids: List of unique chunk identifiers to remove.

        Raises:
            VectorPersistenceError: If deletion fails in ChromaDB.
        """
        if not chunk_ids:
            return

        collection = self._get_collection()
        try:
            collection.delete(ids=chunk_ids)
        except Exception as exc:
            raise VectorPersistenceError("Failed to delete specified vector records.") from exc

    def delete_document_vectors(self, document_id: str) -> int:
        """Deletes all vectors belonging to a given document_id.

        Args:
            document_id: The document identifier whose vectors should be removed.

        Returns:
            int: Number of vectors deleted (0 if unindexed).

        Raises:
            VectorPersistenceError: If deletion fails in ChromaDB.
        """
        if not document_id or not document_id.strip():
            return 0

        existing_ids = self.get_document_chunk_ids(document_id)
        if not existing_ids:
            return 0

        collection = self._get_collection()
        try:
            collection.delete(ids=existing_ids)
            return len(existing_ids)
        except Exception as exc:
            raise VectorPersistenceError(
                f"Failed to delete vectors for document '{document_id}'."
            ) from exc

    def count(self) -> int:
        """Returns the total number of vectors in the collection.

        Raises:
            VectorPersistenceError: If accessing ChromaDB fails.
        """
        collection = self._get_collection()
        try:
            return collection.count()
        except Exception as exc:
            raise VectorPersistenceError("Failed to retrieve vector count.") from exc

    def query_vectors(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        document_id: Optional[str] = None,
        document_ids: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Performs nearest-neighbor similarity search using cosine distance.

        Args:
            query_embedding: Dense query vector with length matching self.dimension.
            top_k: Maximum number of nearest neighbors to retrieve (default: 5).
            document_id: Optional single document ID to restrict results.
            document_ids: Optional sequence of document IDs to restrict results to a subset.

        Returns:
            List[Dict[str, Any]]: Ranked list of matching chunk dictionaries containing
                'chunk_id', 'text', 'metadata', and 'distance'. Empty list if no matches.

        Raises:
            VectorValidationError: If query_embedding, top_k, or document filters fail validation.
            VectorPersistenceError: If the ChromaDB query operation fails.
        """
        # 1. Validate top_k
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise VectorValidationError(
                f"top_k must be an integer greater than or equal to 1, got {top_k}."
            )

        # 2. Validate query_embedding
        if not isinstance(query_embedding, list):
            raise VectorValidationError(
                f"query_embedding must be a list of floats, got {type(query_embedding).__name__}."
            )

        if len(query_embedding) != self.dimension:
            raise VectorValidationError(
                f"query_embedding dimension {len(query_embedding)} does not match expected dimension {self.dimension}."
            )

        for val_idx, val in enumerate(query_embedding):
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise VectorValidationError(
                    f"Non-finite value ({val}) in query_embedding at dimension {val_idx}."
                )

        # 3. Validate document_id / document_ids filter if provided
        where_filter: Optional[Dict[str, Any]] = None
        target_ids: List[str] = []

        if document_ids is not None:
            if not isinstance(document_ids, (list, tuple, set)):
                raise VectorValidationError("document_ids must be a sequence of strings when provided.")
            for idx, did in enumerate(document_ids):
                if not isinstance(did, str) or isinstance(did, bool) or not did.strip():
                    raise VectorValidationError(
                        f"document_ids[{idx}] must be a non-empty string when provided."
                    )
                cleaned = did.strip()
                if cleaned not in target_ids:
                    target_ids.append(cleaned)
        elif document_id is not None:
            if not isinstance(document_id, str) or isinstance(document_id, bool) or not document_id.strip():
                raise VectorValidationError(
                    "document_id filter must be a non-empty string when provided."
                )
            target_ids.append(document_id.strip())

        if len(target_ids) == 1:
            where_filter = {"document_id": target_ids[0]}
        elif len(target_ids) > 1:
            where_filter = {"document_id": {"$in": target_ids}}

        # 4. Handle empty collection safely
        total_count = self.count()
        if total_count == 0:
            return []

        # 5. Cap n_results to available items to prevent driver errors
        n_results = min(top_k, total_count)

        collection = self._get_collection()
        try:
            query_kwargs: Dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"],
            }
            if where_filter is not None:
                query_kwargs["where"] = where_filter

            raw_results = collection.query(**query_kwargs)
        except Exception as exc:
            raise VectorPersistenceError("Failed to query vector database.") from exc

        # 6. Unpack and structure the ranked results
        ids_batch = raw_results.get("ids", [])
        if not ids_batch or not ids_batch[0]:
            return []

        ids = ids_batch[0]
        docs_batch = raw_results.get("documents", [])
        docs = docs_batch[0] if docs_batch and docs_batch[0] else []
        metas_batch = raw_results.get("metadatas", [])
        metas = metas_batch[0] if metas_batch and metas_batch[0] else []
        dists_batch = raw_results.get("distances", [])
        dists = dists_batch[0] if dists_batch and dists_batch[0] else []

        ranked_results: List[Dict[str, Any]] = []
        for i, chunk_id in enumerate(ids):
            text = docs[i] if i < len(docs) else ""
            metadata = metas[i] if i < len(metas) else {}
            distance = float(dists[i]) if i < len(dists) and dists[i] is not None else 0.0

            ranked_results.append({
                "chunk_id": chunk_id,
                "text": text,
                "metadata": metadata,
                "distance": distance,
            })

        return ranked_results


# Global default service instance for FastAPI dependency injection
default_vector_store_service: Optional[VectorStoreService] = None


def get_vector_store_service() -> VectorStoreService:
    """FastAPI dependency provider for VectorStoreService."""
    global default_vector_store_service
    if default_vector_store_service is None:
        default_vector_store_service = VectorStoreService()
    return default_vector_store_service
