"""Tests for RetrievalService and semantic search schemas.

Validates query vectorization, vector store interaction, result mapping,
ranking preservation, document filtering, similarity bounding, and error handling.
All tests run 100% offline using FakeEmbeddingService and isolated temporary directories.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from app.rag.embeddings import (
    EmbeddingError,
    FakeEmbeddingService,
    ModelLoadError,
)
from app.rag.vectorstore import (
    VectorPersistenceError,
    VectorStoreService,
    VectorValidationError,
)
from app.schemas.retrieval import SearchRequest, SearchResponse, SearchResultItem
from app.services.document_service import DocumentNotFoundError, DocumentService
from app.services.retrieval_service import (
    QueryValidationError,
    RetrievalService,
    RetrievedDataValidationError,
)


@pytest.fixture
def retrieval_env(tmp_path: Path):
    """Provides an isolated RetrievalService with fresh temporary directories."""
    upload_dir = tmp_path / "uploads"
    metadata_file = tmp_path / "data" / "documents.json"
    chunks_dir = tmp_path / "data" / "chunks"
    chroma_dir = tmp_path / "data" / "chroma"

    doc_service = DocumentService(
        upload_dir=upload_dir,
        metadata_file=metadata_file,
        chunks_dir=chunks_dir,
    )
    fake_embedding_service = FakeEmbeddingService(dimension=384)
    vector_store = VectorStoreService(
        persist_dir=chroma_dir,
        collection_name="test_retrieval_chunks",
        dimension=384,
    )
    service = RetrievalService(
        embedding_service=fake_embedding_service,
        vector_store_service=vector_store,
        document_service=doc_service,
    )

    return {
        "service": service,
        "doc_service": doc_service,
        "embedding_service": fake_embedding_service,
        "vector_store": vector_store,
        "tmp_path": tmp_path,
    }


def _seed_document_and_chunks(
    doc_service: DocumentService,
    vector_store: VectorStoreService,
    embedding_service: FakeEmbeddingService,
    doc_id: str,
    doc_name: str,
    texts: list[str],
):
    """Helper to populate document manifest and ChromaDB with test chunks."""
    # Register document in manifest using DocumentService's internal dict format
    manifest_record = {
        "id": doc_id,
        "filename": doc_name,
        "content_type": "application/pdf",
        "size_bytes": 1024,
        "uploaded_at": "2026-10-26T12:00:00+00:00",
    }
    manifest = doc_service._read_manifest()
    manifest["documents"][doc_id] = manifest_record
    doc_service._write_manifest_atomic(manifest)

    chunk_ids = [f"{doc_id}_p{i+1}_c{i}" for i in range(len(texts))]
    embeddings = embedding_service.embed_texts(texts)
    metadatas = [
        {
            "document_id": doc_id,
            "document_name": doc_name,
            "page_number": i + 1,
            "chunk_index": i,
            "char_count": len(t),
        }
        for i, t in enumerate(texts)
    ]

    vector_store.upsert_vectors(
        chunk_ids=chunk_ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )


def test_search_schemas_validation():
    """Verify SearchRequest and SearchResponse schema validation and defaults."""
    req = SearchRequest(query="  Operating System Kernel  ")
    assert req.query == "Operating System Kernel"  # Whitespace trimmed
    assert req.top_k == 5
    assert req.document_id is None

    # Empty query raises validation error
    with pytest.raises(ValueError):
        SearchRequest(query="   ")

    # Whitespace-only document_id raises error
    with pytest.raises(ValueError):
        SearchRequest(query="valid query", document_id="   ")

    # top_k bounds
    with pytest.raises(ValueError):
        SearchRequest(query="valid query", top_k=0)

    with pytest.raises(ValueError):
        SearchRequest(query="valid query", top_k=51)


def test_retrieval_service_successful_search(retrieval_env):
    """Verify end-to-end search retrieval and mapping with valid metadata and scores."""
    service = retrieval_env["service"]
    doc_service = retrieval_env["doc_service"]
    vector_store = retrieval_env["vector_store"]
    embedder = retrieval_env["embedding_service"]

    _seed_document_and_chunks(
        doc_service,
        vector_store,
        embedder,
        doc_id="os_doc",
        doc_name="operating_systems.pdf",
        texts=[
            "Process scheduling allocates CPU time to active threads.",
            "Virtual memory translates logical addresses to physical frames.",
        ],
    )

    response = service.search(query="How does process scheduling work?", top_k=2)

    assert isinstance(response, SearchResponse)
    assert response.query == "How does process scheduling work?"
    assert response.results_count == 2
    assert len(response.results) == 2

    first = response.results[0]
    assert isinstance(first, SearchResultItem)
    assert first.document_id == "os_doc"
    assert first.document_name == "operating_systems.pdf"
    assert first.page_number in [1, 2]
    assert 0.0 <= first.similarity <= 1.0
    assert first.distance >= 0.0


def test_retrieval_preserves_ranking_order(retrieval_env):
    """Verify that retrieval service strictly preserves the rank order from vector search."""
    service = retrieval_env["service"]
    vector_store = retrieval_env["vector_store"]

    # Mock query_vectors to return 3 distinct ranked items
    mocked_records = [
        {
            "chunk_id": "c1",
            "text": "Rank 1 match",
            "metadata": {"document_id": "d1", "document_name": "a.pdf", "page_number": 1, "chunk_index": 0},
            "distance": 0.05,
        },
        {
            "chunk_id": "c2",
            "text": "Rank 2 match",
            "metadata": {"document_id": "d1", "document_name": "a.pdf", "page_number": 2, "chunk_index": 1},
            "distance": 0.35,
        },
        {
            "chunk_id": "c3",
            "text": "Rank 3 match",
            "metadata": {"document_id": "d1", "document_name": "a.pdf", "page_number": 3, "chunk_index": 2},
            "distance": 0.85,
        },
    ]

    with patch.object(vector_store, "query_vectors", return_value=mocked_records):
        res = service.search(query="test ranking order", top_k=3)

    assert [r.chunk_id for r in res.results] == ["c1", "c2", "c3"]
    assert res.results[0].distance < res.results[1].distance < res.results[2].distance
    assert res.results[0].similarity > res.results[1].similarity > res.results[2].similarity


def test_retrieval_document_filtering(retrieval_env):
    """Verify that document_id filter restricts search to the target document."""
    service = retrieval_env["service"]
    doc_service = retrieval_env["doc_service"]
    vector_store = retrieval_env["vector_store"]
    embedder = retrieval_env["embedding_service"]

    # Register doc1 and doc2
    _seed_document_and_chunks(
        doc_service, vector_store, embedder,
        doc_id="doc_os", doc_name="os.pdf",
        texts=["Operating systems manage hardware."]
    )
    # Register doc_db in manifest and add chunks
    manifest = doc_service._read_manifest()
    manifest["documents"]["doc_db"] = {
        "id": "doc_db",
        "filename": "db.pdf",
        "content_type": "application/pdf",
        "size_bytes": 500,
        "uploaded_at": "2026-10-26T12:00:00+00:00",
    }
    doc_service._write_manifest_atomic(manifest)
    vector_store.upsert_vectors(
        chunk_ids=["doc_db_p1_c0"],
        embeddings=embedder.embed_texts(["Databases store structured relations."]),
        documents=["Databases store structured relations."],
        metadatas=[{"document_id": "doc_db", "document_name": "db.pdf", "page_number": 1, "chunk_index": 0, "char_count": 38}],
    )

    # Search with document filter for doc_os
    res_os = service.search(query="hardware", top_k=5, document_id="doc_os")
    assert res_os.results_count == 1
    assert res_os.results[0].document_id == "doc_os"

    # Search with document filter for doc_db
    res_db = service.search(query="hardware", top_k=5, document_id="doc_db")
    assert res_db.results_count == 1
    assert res_db.results[0].document_id == "doc_db"


def test_retrieval_unknown_document_id_raises_not_found(retrieval_env):
    """Verify that searching with an unregistered document_id raises DocumentNotFoundError."""
    service = retrieval_env["service"]

    with pytest.raises(DocumentNotFoundError) as exc_info:
        service.search(query="test query", document_id="missing_doc_123")
    assert "missing_doc_123" in str(exc_info.value)


def test_retrieval_known_document_without_chunks_returns_empty(retrieval_env):
    """Verify that searching an existing document that has no indexed chunks returns empty results."""
    service = retrieval_env["service"]
    doc_service = retrieval_env["doc_service"]

    # Register document in manifest without uploading chunks to vector store
    manifest = doc_service._read_manifest()
    manifest["documents"]["empty_doc"] = {
        "id": "empty_doc",
        "filename": "empty.pdf",
        "content_type": "application/pdf",
        "size_bytes": 100,
        "uploaded_at": "2026-10-26T12:00:00+00:00",
    }
    doc_service._write_manifest_atomic(manifest)

    res = service.search(query="anything", document_id="empty_doc")
    assert res.results_count == 0
    assert res.results == []


def test_retrieval_empty_vector_collection_returns_empty(retrieval_env):
    """Verify that searching when the vector store is completely empty returns empty results."""
    service = retrieval_env["service"]

    res = service.search(query="hello academic world")
    assert res.results_count == 0
    assert res.results == []


def test_similarity_score_calculation_and_bounds(retrieval_env):
    """Verify mathematical calculation of geometric similarity score and boundary clamping."""
    service = retrieval_env["service"]
    vector_store = retrieval_env["vector_store"]

    mocked_cases = [
        # Exactly identical: distance 0.0 -> similarity 1.0
        {"chunk_id": "c1", "text": "t", "metadata": {"document_id": "d", "document_name": "f", "page_number": 1, "chunk_index": 0}, "distance": 0.0},
        # Intermediate distance: 0.3 -> similarity 0.7
        {"chunk_id": "c2", "text": "t", "metadata": {"document_id": "d", "document_name": "f", "page_number": 1, "chunk_index": 1}, "distance": 0.3},
        # Orthogonal: distance 1.0 -> similarity 0.0
        {"chunk_id": "c3", "text": "t", "metadata": {"document_id": "d", "document_name": "f", "page_number": 1, "chunk_index": 2}, "distance": 1.0},
        # Opposite: distance 1.8 -> clamped similarity 0.0
        {"chunk_id": "c4", "text": "t", "metadata": {"document_id": "d", "document_name": "f", "page_number": 1, "chunk_index": 3}, "distance": 1.8},
    ]

    with patch.object(vector_store, "query_vectors", return_value=mocked_cases):
        res = service.search(query="test scores", top_k=4)

    sims = [r.similarity for r in res.results]
    assert pytest.approx(sims[0]) == 1.0
    assert pytest.approx(sims[1]) == 0.7
    assert pytest.approx(sims[2]) == 0.0
    assert pytest.approx(sims[3]) == 0.0  # Clamped, never negative


def test_retrieval_service_validation_errors(retrieval_env):
    """Verify validation of invalid query strings, out-of-range top_k, and malformed document IDs."""
    service = retrieval_env["service"]

    # Empty or whitespace query
    with pytest.raises(QueryValidationError):
        service.search(query="")

    with pytest.raises(QueryValidationError):
        service.search(query="   \t\n  ")

    # Excessive query length (>1000 characters)
    with pytest.raises(QueryValidationError) as exc:
        service.search(query="a" * 1001)
    assert "maximum allowed length" in str(exc.value)

    # Invalid top_k
    for bad_k in [0, -1, 51, "5", True]:
        with pytest.raises(QueryValidationError):
            service.search(query="valid query", top_k=bad_k)

    # Empty or invalid document_id
    for bad_doc in ["", "   ", 123]:
        with pytest.raises(QueryValidationError):
            service.search(query="valid query", document_id=bad_doc)


def test_retrieval_malformed_retrieved_metadata_raises_error(retrieval_env):
    """Verify that retrieved records with missing required academic provenance raise RetrievedDataValidationError."""
    service = retrieval_env["service"]
    vector_store = retrieval_env["vector_store"]

    # Missing page_number in metadata
    corrupt_record = [
        {
            "chunk_id": "corrupt_c1",
            "text": "Some text",
            "metadata": {"document_id": "d1", "document_name": "a.pdf"},  # missing page_number & chunk_index
            "distance": 0.1,
        }
    ]

    with patch.object(vector_store, "query_vectors", return_value=corrupt_record):
        with pytest.raises(RetrievedDataValidationError) as exc:
            service.search(query="search for corrupt chunk")
        assert "missing required academic metadata" in str(exc.value)


def test_retrieval_service_passes_through_embedding_error(retrieval_env):
    """Verify that EmbeddingService failures propagate cleanly."""
    service = retrieval_env["service"]
    embedder = retrieval_env["embedding_service"]

    with patch.object(embedder, "embed_query", side_effect=ModelLoadError("Model crashed")):
        with pytest.raises(ModelLoadError):
            service.search(query="trigger embedding crash")


def test_retrieval_service_passes_through_vector_store_error(retrieval_env):
    """Verify that VectorStoreService failures propagate cleanly."""
    service = retrieval_env["service"]
    vector_store = retrieval_env["vector_store"]

    with patch.object(vector_store, "query_vectors", side_effect=VectorPersistenceError("ChromaDB error")):
        with pytest.raises(VectorPersistenceError):
            service.search(query="trigger vectorstore error")
