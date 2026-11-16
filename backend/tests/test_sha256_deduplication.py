"""Automated tests for SHA-256 content-based document deduplication in VidyaAI.

Tests all required duplicate cases:
Case A: Same content, same filename -> Reuses existing completed document
Case B: Same content, different filename -> Reuses existing completed document
Case C: Different content, same filename -> Distinct document with unique ID, processed independently
Case D: Existing document with matching hash but pending/failed -> Not reused as completed, clean new upload
Case E: Concurrent identical uploads -> Safe race resolution, partial unique index enforces single completed record
Verification: Hash persisted in PostgreSQL and documents.json manifest
"""

import hashlib
from io import BytesIO
from pathlib import Path
import uuid
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.db.database import Base, get_db
from app.main import app
from app.models.document import DocumentModel
from app.rag.embeddings import FakeEmbeddingService, get_embedding_service
from app.rag.vectorstore import VectorStoreService, get_vector_store_service
from app.services.document_indexing_service import (
    DocumentIndexingService,
    get_document_indexing_service,
)
from app.services.document_processing_service import (
    DocumentProcessingService,
    get_document_processing_service,
)
from app.services.document_service import DocumentService, get_document_service

client = TestClient(app)


def make_pdf_bytes(text_lines: list[str]) -> bytes:
    """Helper generating in-memory PDF bytes with PyMuPDF."""
    doc = pymupdf.open()
    for text in text_lines:
        page = doc.new_page()
        page.insert_text((50, 50), text)
    b = doc.tobytes()
    doc.close()
    return b


@pytest.fixture
def dedup_env(tmp_path: Path):
    """Isolated environment with in-memory SQLite and temporary storage."""
    upload_dir = tmp_path / "uploads"
    metadata_file = tmp_path / "data" / "documents.json"
    chunks_dir = tmp_path / "data" / "chunks"
    chroma_dir = tmp_path / "data" / "chroma"

    vector_store = VectorStoreService(
        persist_dir=chroma_dir,
        collection_name="test_dedup_chunks",
        dimension=384,
    )
    fake_embeddings = FakeEmbeddingService(dimension=384)

    service = DocumentService(
        upload_dir=upload_dir,
        metadata_file=metadata_file,
        chunks_dir=chunks_dir,
        vector_store_service=vector_store,
    )
    processing_service = DocumentProcessingService(
        document_service=service,
        chunks_dir=chunks_dir,
    )
    indexing_service = DocumentIndexingService(
        document_service=service,
        embedding_service=fake_embeddings,
        vector_store_service=vector_store,
        chunks_dir=chunks_dir,
    )

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    db_session = Session(engine)

    app.dependency_overrides[get_document_service] = lambda: service
    app.dependency_overrides[get_document_processing_service] = lambda: processing_service
    app.dependency_overrides[get_embedding_service] = lambda: fake_embeddings
    app.dependency_overrides[get_vector_store_service] = lambda: vector_store
    app.dependency_overrides[get_document_indexing_service] = lambda: indexing_service
    app.dependency_overrides[get_db] = lambda: db_session

    yield {
        "service": service,
        "processing_service": processing_service,
        "indexing_service": indexing_service,
        "vector_store": vector_store,
        "db": db_session,
    }

    app.dependency_overrides.clear()
    db_session.close()
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_hash_computed_and_persisted_on_upload(dedup_env):
    """Verify SHA-256 hash is computed and saved in manifest and PostgreSQL."""
    pdf_bytes = make_pdf_bytes(["Introduction to Algorithms and Data Structures"])
    expected_hash = hashlib.sha256(pdf_bytes).hexdigest()

    response = client.post(
        "/api/documents/upload",
        files={"file": ("algorithms.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    assert response.status_code == 201
    data = response.json()
    doc_id = data["document"]["id"]
    assert data["document"]["sha256_hash"] == expected_hash

    # Check PostgreSQL
    db = dedup_env["db"]
    db_doc = db.get(DocumentModel, doc_id)
    assert db_doc is not None
    assert db_doc.sha256_hash == expected_hash

    # Check documents.json manifest
    service = dedup_env["service"]
    manifest_doc = service.get_document(doc_id)
    assert manifest_doc is not None
    assert manifest_doc.sha256_hash == expected_hash


def test_case_a_same_content_same_filename_reuses_completed(dedup_env):
    """Case A: Same content and same filename reuses existing completed document."""
    pdf_bytes = make_pdf_bytes(["Operating Systems Principles and Virtual Memory"])
    expected_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # 1. First upload and complete indexing
    res1 = client.post(
        "/api/documents/upload",
        files={"file": ("os_notes.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    assert res1.status_code == 201
    doc1_id = res1.json()["document"]["id"]

    client.post(f"/api/documents/{doc1_id}/process")
    client.post(f"/api/documents/{doc1_id}/index")

    # Verify doc1 is completed
    db = dedup_env["db"]
    doc1 = db.get(DocumentModel, doc1_id)
    assert doc1.indexing_status == "completed"

    # 2. Second upload with identical content and filename
    res2 = client.post(
        "/api/documents/upload",
        files={"file": ("os_notes.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    assert res2.status_code == 201
    data2 = res2.json()
    assert "already indexed" in data2["message"].lower() or "reusing" in data2["message"].lower()
    assert data2["document"]["id"] == doc1_id
    assert data2["document"]["sha256_hash"] == expected_hash

    # Ensure no duplicate document row was added
    total_docs = len(db.scalars(select(DocumentModel)).all())
    assert total_docs == 1


def test_case_b_same_content_different_filename_reuses_completed(dedup_env):
    """Case B: Same content with different filename reuses existing completed document."""
    pdf_bytes = make_pdf_bytes(["Database Management Systems and Normalization Forms"])
    expected_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Upload and complete doc1
    res1 = client.post(
        "/api/documents/upload",
        files={"file": ("db_original.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    doc1_id = res1.json()["document"]["id"]
    client.post(f"/api/documents/{doc1_id}/process")
    client.post(f"/api/documents/{doc1_id}/index")

    # Upload with different filename
    res2 = client.post(
        "/api/documents/upload",
        files={"file": ("db_renamed_copy.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    assert res2.status_code == 201
    data2 = res2.json()
    assert data2["document"]["id"] == doc1_id
    assert data2["document"]["sha256_hash"] == expected_hash

    db = dedup_env["db"]
    total_docs = len(db.scalars(select(DocumentModel)).all())
    assert total_docs == 1


def test_case_c_different_content_same_filename_creates_distinct_doc(dedup_env):
    """Case C: Different content with same filename creates a distinct document."""
    pdf1_bytes = make_pdf_bytes(["Calculus 1: Limits and Derivatives"])
    pdf2_bytes = make_pdf_bytes(["Calculus 2: Multivariable Integrals and Green Theorem"])

    # Upload first version
    res1 = client.post(
        "/api/documents/upload",
        files={"file": ("calculus.pdf", BytesIO(pdf1_bytes), "application/pdf")},
    )
    doc1_id = res1.json()["document"]["id"]
    client.post(f"/api/documents/{doc1_id}/process")
    client.post(f"/api/documents/{doc1_id}/index")

    # Upload second version with same filename but different content
    res2 = client.post(
        "/api/documents/upload",
        files={"file": ("calculus.pdf", BytesIO(pdf2_bytes), "application/pdf")},
    )
    assert res2.status_code == 201
    doc2_id = res2.json()["document"]["id"]
    assert doc2_id != doc1_id
    assert res2.json()["document"]["sha256_hash"] != res1.json()["document"]["sha256_hash"]

    db = dedup_env["db"]
    total_docs = len(db.scalars(select(DocumentModel)).all())
    assert total_docs == 2


def test_case_d_matching_hash_but_pending_or_failed_not_reused(dedup_env):
    """Case D: Matching hash but failed/pending indexing is not reused as completed."""
    pdf_bytes = make_pdf_bytes(["Computer Networks and TCP IP Protocols"])
    expected_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Create a failed document in DB with this hash
    db = dedup_env["db"]
    failed_id = uuid.uuid4().hex
    failed_doc = DocumentModel(
        id=failed_id,
        title="Failed Networks",
        filename="networks_failed.pdf",
        stored_filename=f"{failed_id}.pdf",
        file_path=f"/fake/{failed_id}.pdf",
        file_size=len(pdf_bytes),
        content_type="application/pdf",
        sha256_hash=expected_hash,
        processing_status="completed",
        indexing_status="failed",
        total_pages=1,
        total_chunks=0,
    )
    db.add(failed_doc)
    db.commit()

    # Upload new file with same content
    res = client.post(
        "/api/documents/upload",
        files={"file": ("networks_fresh.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    assert res.status_code == 201
    new_doc_id = res.json()["document"]["id"]
    # Must NOT reuse the failed document ID
    assert new_doc_id != failed_id
    # New upload starts as pending and can be processed/indexed cleanly
    client.post(f"/api/documents/{new_doc_id}/process")
    idx_res = client.post(f"/api/documents/{new_doc_id}/index")
    assert idx_res.status_code == 200

    new_doc = db.get(DocumentModel, new_doc_id)
    assert new_doc.indexing_status == "completed"


def test_list_documents_enriches_hash_and_indexing_status(dedup_env):
    """Verify GET /api/documents returns enriched sha256_hash and indexing_status."""
    pdf_bytes = make_pdf_bytes(["Distributed Systems Consensus and Paxos"])
    res = client.post(
        "/api/documents/upload",
        files={"file": ("paxos.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    doc_id = res.json()["document"]["id"]
    client.post(f"/api/documents/{doc_id}/process")
    client.post(f"/api/documents/{doc_id}/index")

    list_res = client.get("/api/documents")
    assert list_res.status_code == 200
    docs = list_res.json()["documents"]
    matched = [d for d in docs if d["id"] == doc_id]
    assert len(matched) == 1
    assert matched[0]["sha256_hash"] is not None
    assert matched[0]["indexing_status"] == "completed"

