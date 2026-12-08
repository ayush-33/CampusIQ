"""Tests for DocumentIndexingService and POST /api/documents/{document_id}/index.

Validates end-to-end indexing, safe re-indexing with stale-chunk pruning,
input validation, failure handling, and error response sanitization.
All tests use temporary directories and FakeEmbeddingService for fast, offline execution.
"""

from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.db.database import Base, get_db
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
from app.services.document_indexing_service import (
    DocumentIndexingService,
    DocumentNotProcessedError,
    InvalidChunkDataError,
    get_document_indexing_service,
)
from app.services.document_processing_service import (
    DocumentProcessingService,
    get_document_processing_service,
)
from app.services.document_service import DocumentService, get_document_service

client = TestClient(app)


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Helper generating in-memory PDF bytes with PyMuPDF."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((50, 50), text)
    b = doc.tobytes()
    doc.close()
    return b


@pytest.fixture
def indexing_environment(tmp_path: Path):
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
    processing_service = DocumentProcessingService(
        document_service=doc_service,
        chunks_dir=chunks_dir,
    )
    fake_embedding_service = FakeEmbeddingService(dimension=384)
    vector_store_service = VectorStoreService(
        persist_dir=chroma_dir,
        collection_name="test_indexing_chunks",
        dimension=384,
    )
    indexing_service = DocumentIndexingService(
        document_service=doc_service,
        embedding_service=fake_embedding_service,
        vector_store_service=vector_store_service,
        chunks_dir=chunks_dir,
    )

    # In-memory isolated database for metadata synchronization
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    db_session = Session(engine)

    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_document_processing_service] = lambda: processing_service
    app.dependency_overrides[get_embedding_service] = lambda: fake_embedding_service
    app.dependency_overrides[get_vector_store_service] = lambda: vector_store_service
    app.dependency_overrides[get_document_indexing_service] = lambda: indexing_service
    app.dependency_overrides[get_db] = lambda: db_session

    yield {
        "doc_service": doc_service,
        "processing_service": processing_service,
        "embedding_service": fake_embedding_service,
        "vector_store_service": vector_store_service,
        "indexing_service": indexing_service,
        "chunks_dir": chunks_dir,
        "db_session": db_session,
    }

    app.dependency_overrides.clear()
    db_session.close()
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_index_document_end_to_end_success(indexing_environment):
    """Verify successful indexing workflow: upload -> process -> index."""
    pdf_bytes = make_pdf_bytes(["Operating Systems lecture on virtual memory and paging."])
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("os_lecture.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    assert upload_res.status_code == 201
    doc_id = upload_res.json()["document"]["id"]

    # Process into chunks
    process_res = client.post(f"/api/documents/{doc_id}/process")
    assert process_res.status_code == 200
    total_chunks = process_res.json()["total_chunks"]
    assert total_chunks >= 1

    # Index into ChromaDB
    index_res = client.post(f"/api/documents/{doc_id}/index")
    assert index_res.status_code == 200
    data = index_res.json()

    assert data["message"] == "Document indexed successfully"
    assert data["document_id"] == doc_id
    assert data["document_name"] == "os_lecture.pdf"
    assert data["chunks_indexed"] == total_chunks
    assert data["embedding_dimension"] == 384
    assert data["collection_name"] == "test_indexing_chunks"

    # Verify vector store records
    vector_store = indexing_environment["vector_store_service"]
    assert vector_store.count() == total_chunks
    stored_ids = vector_store.get_document_chunk_ids(doc_id)
    assert len(stored_ids) == total_chunks


def test_index_unprocessed_document_returns_400(indexing_environment):
    """Verify that attempting to index a document without processing returns HTTP 400."""
    pdf_bytes = make_pdf_bytes(["Some text."])
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("unprocessed.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    doc_id = upload_res.json()["document"]["id"]

    # Call index without calling /process
    index_res = client.post(f"/api/documents/{doc_id}/index")
    assert index_res.status_code == 400
    assert "not been processed yet" in index_res.json()["detail"].lower()


def test_index_unknown_document_returns_404(indexing_environment):
    """Verify indexing an unknown document ID returns HTTP 404."""
    index_res = client.post("/api/documents/unknown-doc-id-777/index")
    assert index_res.status_code == 404
    assert "not found" in index_res.json()["detail"].lower()


def test_index_corrupted_chunk_json_returns_422(indexing_environment):
    """Verify that a corrupted chunk JSON file returns HTTP 422."""
    pdf_bytes = make_pdf_bytes(["Valid PDF text."])
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("doc.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    doc_id = upload_res.json()["document"]["id"]

    # Write corrupt JSON to chunk path
    chunk_file = indexing_environment["chunks_dir"] / f"{doc_id}.json"
    chunk_file.parent.mkdir(parents=True, exist_ok=True)
    chunk_file.write_text("{ corrupt json data ::::", encoding="utf-8")

    index_res = client.post(f"/api/documents/{doc_id}/index")
    assert index_res.status_code == 422
    assert "corrupted" in index_res.json()["detail"].lower()


def test_index_empty_chunk_list_returns_422(indexing_environment):
    """Verify that an empty chunk list in the chunk file returns HTTP 422."""
    pdf_bytes = make_pdf_bytes(["Valid PDF text."])
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("doc.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    doc_id = upload_res.json()["document"]["id"]

    # Write empty list to chunk path
    chunk_file = indexing_environment["chunks_dir"] / f"{doc_id}.json"
    chunk_file.parent.mkdir(parents=True, exist_ok=True)
    chunk_file.write_text("[]", encoding="utf-8")

    index_res = client.post(f"/api/documents/{doc_id}/index")
    assert index_res.status_code == 422
    assert "no extractable chunks" in index_res.json()["detail"].lower()


def test_index_chunk_document_id_mismatch_returns_422(indexing_environment):
    """Verify that a chunk file containing chunks with mismatched document_id returns HTTP 422."""
    pdf_bytes = make_pdf_bytes(["Valid PDF text."])
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("doc.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    doc_id = upload_res.json()["document"]["id"]

    chunk_file = indexing_environment["chunks_dir"] / f"{doc_id}.json"
    chunk_file.parent.mkdir(parents=True, exist_ok=True)
    malformed_chunk = [
        {
            "chunk_id": f"{doc_id}_p1_c0",
            "document_id": "completely_different_document_id",
            "document_name": "doc.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": "Some text",
            "char_count": 9,
        }
    ]
    chunk_file.write_text(json.dumps(malformed_chunk), encoding="utf-8")

    index_res = client.post(f"/api/documents/{doc_id}/index")
    assert index_res.status_code == 422
    assert "mismatch" in index_res.json()["detail"].lower()


def test_repeated_indexing_idempotent_no_duplicates(indexing_environment):
    """Verify that indexing the same document repeatedly updates vectors in-place without creating duplicates."""
    pdf_bytes = make_pdf_bytes(["Algorithms lecture on Dynamic Programming."])
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("algo.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    doc_id = upload_res.json()["document"]["id"]

    client.post(f"/api/documents/{doc_id}/process")

    # Index 1st time
    res1 = client.post(f"/api/documents/{doc_id}/index")
    assert res1.status_code == 200
    count1 = indexing_environment["vector_store_service"].count()

    # Index 2nd time
    res2 = client.post(f"/api/documents/{doc_id}/index")
    assert res2.status_code == 200
    count2 = indexing_environment["vector_store_service"].count()

    assert count1 == count2


def test_reindexing_prunes_stale_chunk_ids(indexing_environment):
    """Verify that re-indexing prunes obsolete chunk IDs if the chunk count decreases."""
    pdf_bytes = make_pdf_bytes(["Text"])
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("test.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    doc_id = upload_res.json()["document"]["id"]

    chunk_file = indexing_environment["chunks_dir"] / f"{doc_id}.json"
    chunk_file.parent.mkdir(parents=True, exist_ok=True)

    # 1. Initial chunk set: 3 chunks
    chunks_v1 = [
        {
            "chunk_id": f"{doc_id}_p1_c0",
            "document_id": doc_id,
            "document_name": "test.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": "Chunk 0",
            "char_count": 7,
        },
        {
            "chunk_id": f"{doc_id}_p1_c1",
            "document_id": doc_id,
            "document_name": "test.pdf",
            "page_number": 1,
            "chunk_index": 1,
            "text": "Chunk 1",
            "char_count": 7,
        },
        {
            "chunk_id": f"{doc_id}_p1_c2",
            "document_id": doc_id,
            "document_name": "test.pdf",
            "page_number": 1,
            "chunk_index": 2,
            "text": "Chunk 2",
            "char_count": 7,
        },
    ]
    chunk_file.write_text(json.dumps(chunks_v1), encoding="utf-8")

    res1 = client.post(f"/api/documents/{doc_id}/index")
    assert res1.status_code == 200
    vector_store = indexing_environment["vector_store_service"]
    assert vector_store.count() == 3
    assert set(vector_store.get_document_chunk_ids(doc_id)) == {
        f"{doc_id}_p1_c0",
        f"{doc_id}_p1_c1",
        f"{doc_id}_p1_c2",
    }

    # 2. Update chunk set to only 1 chunk (c1 and c2 are now stale)
    chunks_v2 = [
        {
            "chunk_id": f"{doc_id}_p1_c0",
            "document_id": doc_id,
            "document_name": "test.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": "Updated Chunk 0",
            "char_count": 15,
        }
    ]
    chunk_file.write_text(json.dumps(chunks_v2), encoding="utf-8")

    res2 = client.post(f"/api/documents/{doc_id}/index")
    assert res2.status_code == 200

    # Total count in ChromaDB must now be 1, stale IDs pruned!
    assert vector_store.count() == 1
    assert vector_store.get_document_chunk_ids(doc_id) == [f"{doc_id}_p1_c0"]


def test_reindexing_failure_preserves_existing_vectors(indexing_environment):
    """Verify that if embedding generation fails during re-indexing, existing vectors are NOT deleted."""
    pdf_bytes = make_pdf_bytes(["Initial reliable text content."])
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("stable.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    doc_id = upload_res.json()["document"]["id"]

    client.post(f"/api/documents/{doc_id}/process")
    res1 = client.post(f"/api/documents/{doc_id}/index")
    assert res1.status_code == 200

    vector_store = indexing_environment["vector_store_service"]
    initial_count = vector_store.count()
    assert initial_count >= 1

    # Simulate an embedding generation error on a re-indexing attempt
    with patch.object(
        indexing_environment["embedding_service"],
        "embed_texts",
        side_effect=EmbeddingError("Simulated GPU/encoder error"),
    ):
        res2 = client.post(f"/api/documents/{doc_id}/index")
        assert res2.status_code == 500

    # Existing vectors in ChromaDB must remain completely intact!
    assert vector_store.count() == initial_count


def test_model_load_error_returns_503(indexing_environment):
    """Verify that a ModelLoadError returns HTTP 503 without leaking stack traces."""
    pdf_bytes = make_pdf_bytes(["Text"])
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("test.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    doc_id = upload_res.json()["document"]["id"]
    client.post(f"/api/documents/{doc_id}/process")

    with patch.object(
        indexing_environment["embedding_service"],
        "embed_texts",
        side_effect=ModelLoadError("Simulated model loading error"),
    ):
        res = client.post(f"/api/documents/{doc_id}/index")
        assert res.status_code == 503
        assert "unavailable" in res.json()["detail"].lower()


def test_vector_persistence_error_returns_500(indexing_environment):
    """Verify that ChromaDB persistence errors return HTTP 500 without leaking database details."""
    pdf_bytes = make_pdf_bytes(["Text"])
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("test.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    doc_id = upload_res.json()["document"]["id"]
    client.post(f"/api/documents/{doc_id}/process")

    with patch.object(
        indexing_environment["vector_store_service"],
        "upsert_vectors",
        side_effect=VectorPersistenceError("Simulated database failure"),
    ):
        res = client.post(f"/api/documents/{doc_id}/index")
        assert res.status_code == 500
        assert "error occurred" in res.json()["detail"].lower()
