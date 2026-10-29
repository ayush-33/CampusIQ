"""Integration tests for POST /api/search endpoint.

Validates semantic search execution, top_k limits, document filtering,
empty result handling, Pydantic 422 errors, 404 not found, error sanitization,
and non-interference with existing routes.
All tests run 100% offline using FakeEmbeddingService and temporary isolated storage.
"""

from pathlib import Path
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.rag.embeddings import (
    EmbeddingError,
    FakeEmbeddingService,
    ModelLoadError,
    get_embedding_service,
)
from app.rag.vectorstore import (
    VectorPersistenceError,
    VectorStoreService,
    get_vector_store_service,
)
from app.services.document_service import DocumentService, get_document_service
from app.services.retrieval_service import (
    RetrievalService,
    RetrievedDataValidationError,
    get_retrieval_service,
)

client = TestClient(app)


@pytest.fixture
def search_api_env(tmp_path: Path):
    """Fixture providing isolated services and FastAPI dependency overrides."""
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
    vector_store_service = VectorStoreService(
        persist_dir=chroma_dir,
        collection_name="test_search_api_chunks",
        dimension=384,
    )
    retrieval_service = RetrievalService(
        embedding_service=fake_embedding_service,
        vector_store_service=vector_store_service,
        document_service=doc_service,
    )

    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_embedding_service] = lambda: fake_embedding_service
    app.dependency_overrides[get_vector_store_service] = lambda: vector_store_service
    app.dependency_overrides[get_retrieval_service] = lambda: retrieval_service

    yield {
        "doc_service": doc_service,
        "embedding_service": fake_embedding_service,
        "vector_store_service": vector_store_service,
        "retrieval_service": retrieval_service,
    }

    app.dependency_overrides.clear()


def _seed_document_chunks(
    doc_service: DocumentService,
    vector_store: VectorStoreService,
    embedder: FakeEmbeddingService,
    doc_id: str,
    doc_name: str,
    chunks_data: list[tuple[int, int, str]],  # (page, index, text)
):
    """Seeds document in manifest and chunks in ChromaDB."""
    manifest = doc_service._read_manifest()
    manifest["documents"][doc_id] = {
        "id": doc_id,
        "filename": doc_name,
        "content_type": "application/pdf",
        "size_bytes": 1024,
        "uploaded_at": "2026-10-26T12:00:00+00:00",
    }
    doc_service._write_manifest_atomic(manifest)

    texts = [c[2] for c in chunks_data]
    chunk_ids = [f"{doc_id}_p{c[0]}_c{c[1]}" for c in chunks_data]
    embeddings = embedder.embed_texts(texts)
    metadatas = [
        {
            "document_id": doc_id,
            "document_name": doc_name,
            "page_number": c[0],
            "chunk_index": c[1],
            "char_count": len(c[2]),
        }
        for c in chunks_data
    ]

    vector_store.upsert_vectors(chunk_ids, embeddings, texts, metadatas)


def test_search_api_successful_retrieval(search_api_env):
    """Verify POST /api/search returns 200 with ranked results and full provenance."""
    doc_service = search_api_env["doc_service"]
    vector_store = search_api_env["vector_store_service"]
    embedder = search_api_env["embedding_service"]

    _seed_document_chunks(
        doc_service,
        vector_store,
        embedder,
        doc_id="os_book",
        doc_name="operating_systems.pdf",
        chunks_data=[
            (1, 0, "A process is an execution context with dedicated address space."),
            (2, 1, "Multithreading enables concurrent execution within a single address space."),
        ],
    )

    payload = {
        "query": "What is the difference between a process and a thread?",
        "top_k": 2,
    }

    response = client.post("/api/search", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert data["query"] == "What is the difference between a process and a thread?"
    assert data["results_count"] == 2
    assert len(data["results"]) == 2

    first = data["results"][0]
    assert first["document_id"] == "os_book"
    assert first["document_name"] == "operating_systems.pdf"
    assert "page_number" in first
    assert "chunk_index" in first
    assert "text" in first
    assert "distance" in first
    assert "similarity" in first
    assert 0.0 <= first["similarity"] <= 1.0
    assert first["distance"] >= 0.0


def test_search_api_top_k_limiting(search_api_env):
    """Verify that top_k restricts the maximum number of returned results."""
    doc_service = search_api_env["doc_service"]
    vector_store = search_api_env["vector_store_service"]
    embedder = search_api_env["embedding_service"]

    _seed_document_chunks(
        doc_service,
        vector_store,
        embedder,
        doc_id="large_doc",
        doc_name="network_networks.pdf",
        chunks_data=[(i + 1, i, f"Network protocol chunk {i}") for i in range(10)],
    )

    # Request top_k = 3
    response = client.post("/api/search", json={"query": "protocols", "top_k": 3})
    assert response.status_code == 200
    data = response.json()
    assert data["results_count"] == 3
    assert len(data["results"]) == 3


def test_search_api_document_scoped_filtering(search_api_env):
    """Verify that document_id restricts results exclusively to that document."""
    doc_service = search_api_env["doc_service"]
    vector_store = search_api_env["vector_store_service"]
    embedder = search_api_env["embedding_service"]

    _seed_document_chunks(
        doc_service, vector_store, embedder,
        doc_id="physics_doc", doc_name="physics.pdf",
        chunks_data=[(1, 0, "Quantum entanglement occurs when particles share states.")],
    )
    _seed_document_chunks(
        doc_service, vector_store, embedder,
        doc_id="history_doc", doc_name="history.pdf",
        chunks_data=[(1, 0, "The Industrial Revolution began in the late 18th century.")],
    )

    payload = {
        "query": "revolution physics particles",
        "top_k": 5,
        "document_id": "physics_doc",
    }
    response = client.post("/api/search", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert data["results_count"] == 1
    assert data["results"][0]["document_id"] == "physics_doc"
    assert data["results"][0]["document_name"] == "physics.pdf"


def test_search_api_unknown_document_id_returns_404(search_api_env):
    """Verify that searching with an unknown document_id returns HTTP 404."""
    payload = {
        "query": "Valid academic query",
        "document_id": "nonexistent_doc_id_999",
    }
    response = client.post("/api/search", json=payload)
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_search_api_empty_collection_returns_200_empty_results(search_api_env):
    """Verify that an empty vector collection returns HTTP 200 with results_count: 0."""
    response = client.post("/api/search", json={"query": "Algorithms and data structures"})
    assert response.status_code == 200
    data = response.json()
    assert data["results_count"] == 0
    assert data["results"] == []


def test_search_api_validation_missing_or_empty_query(search_api_env):
    """Verify that empty, whitespace, or missing query returns HTTP 422."""
    # Missing query
    res_missing = client.post("/api/search", json={"top_k": 5})
    assert res_missing.status_code == 422

    # Empty string
    res_empty = client.post("/api/search", json={"query": ""})
    assert res_empty.status_code == 422

    # Whitespace only
    res_ws = client.post("/api/search", json={"query": "    \t\n  "})
    assert res_ws.status_code == 422


def test_search_api_validation_top_k_bounds(search_api_env):
    """Verify that top_k < 1 or > 50 returns HTTP 422."""
    res_zero = client.post("/api/search", json={"query": "test query", "top_k": 0})
    assert res_zero.status_code == 422

    res_too_high = client.post("/api/search", json={"query": "test query", "top_k": 51})
    assert res_too_high.status_code == 422

    res_negative = client.post("/api/search", json={"query": "test query", "top_k": -5})
    assert res_negative.status_code == 422


def test_search_api_model_load_failure_returns_503(search_api_env):
    """Verify that ModelLoadError returns HTTP 503 without leaking stack trace."""
    embedder = search_api_env["embedding_service"]

    with patch.object(embedder, "embed_query", side_effect=ModelLoadError("Model failed")):
        response = client.post("/api/search", json={"query": "test query"})
        assert response.status_code == 503
        assert "unavailable" in response.json()["detail"].lower()


def test_search_api_vector_store_failure_returns_500(search_api_env):
    """Verify that VectorPersistenceError returns a sanitized HTTP 500 without leaking file paths."""
    vector_store = search_api_env["vector_store_service"]

    with patch.object(vector_store, "query_vectors", side_effect=VectorPersistenceError("Secret path C:\\internal")):
        response = client.post("/api/search", json={"query": "test query"})
        assert response.status_code == 500
        assert "C:\\internal" not in response.json()["detail"]
        assert "error occurred while retrieving" in response.json()["detail"].lower()


def test_search_api_corrupted_metadata_returns_500(search_api_env):
    """Verify that RetrievedDataValidationError returns a controlled HTTP 500."""
    retrieval_service = search_api_env["retrieval_service"]

    with patch.object(
        retrieval_service,
        "search",
        side_effect=RetrievedDataValidationError("Corrupted metadata detected"),
    ):
        response = client.post("/api/search", json={"query": "test query"})
        assert response.status_code == 500
        assert "invalid or corrupted metadata" in response.json()["detail"].lower()


def test_existing_endpoints_continue_working(search_api_env):
    """Verify that mounting /api/search did not disrupt existing /api/health or /api/documents."""
    # Health check
    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    assert res_health.json() == {"status": "ok"}

    # List documents
    res_docs = client.get("/api/documents")
    assert res_docs.status_code == 200
    assert "documents" in res_docs.json()
    assert "total" in res_docs.json()
