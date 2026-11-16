from io import BytesIO
from pathlib import Path
from unittest.mock import patch
import pytest
import pymupdf
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.db.database import Base, get_db
from app.main import app
from app.models.document import DocumentModel
from app.rag.embeddings import FakeEmbeddingService, get_embedding_service
from app.rag.vectorstore import (
    VectorPersistenceError,
    VectorStoreService,
    get_vector_store_service,
)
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


def make_pdf_bytes(pages: list[str], password: str | None = None) -> bytes:
    """Helper generating in-memory PDF bytes with real PyMuPDF content."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((50, 50), text)
    if password:
        b = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw=password,
        )
    else:
        b = doc.tobytes()
    doc.close()
    return b


@pytest.fixture
def temp_document_service(tmp_path: Path):
    """Fixture providing isolated DocumentService, DocumentProcessingService, VectorStoreService, and DocumentIndexingService."""
    upload_dir = tmp_path / "uploads"
    metadata_file = tmp_path / "data" / "documents.json"
    chunks_dir = tmp_path / "data" / "chunks"
    chroma_dir = tmp_path / "data" / "chroma"

    vector_store = VectorStoreService(
        persist_dir=chroma_dir,
        collection_name="test_documents_chunks",
        dimension=384,
    )
    fake_embeddings = FakeEmbeddingService(dimension=384)

    service = DocumentService(
        upload_dir=upload_dir,
        metadata_file=metadata_file,
        max_size_bytes=10 * 1024 * 1024,  # 10 MiB default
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

    # Attach references for test assertions
    service.processing_service = processing_service
    service.vector_store = vector_store
    service.fake_embeddings = fake_embeddings
    service.indexing_service = indexing_service

    # In-memory SQLite database for isolated document metadata tests
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    db_session = Session(engine)

    app.dependency_overrides[get_document_service] = lambda: service
    app.dependency_overrides[get_document_processing_service] = lambda: processing_service
    app.dependency_overrides[get_vector_store_service] = lambda: vector_store
    app.dependency_overrides[get_embedding_service] = lambda: fake_embeddings
    app.dependency_overrides[get_document_indexing_service] = lambda: indexing_service
    app.dependency_overrides[get_db] = lambda: db_session

    service.db_session = db_session

    yield service

    app.dependency_overrides.clear()
    db_session.close()
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def sample_pdf_content() -> bytes:
    """Fixture returning minimal valid PDF content starting with %PDF- header."""
    return b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF"


def test_list_documents_empty(temp_document_service):
    """Verify that an empty repository returns an empty list and total of zero."""
    response = client.get("/api/documents")

    assert response.status_code == 200
    data = response.json()
    assert data["documents"] == []
    assert data["total"] == 0


def test_upload_valid_pdf(temp_document_service, sample_pdf_content):
    """Verify successful upload of a valid PDF document."""
    files = {
        "file": ("data-structures.pdf", BytesIO(sample_pdf_content), "application/pdf")
    }
    response = client.post("/api/documents/upload", files=files)

    assert response.status_code == 201
    data = response.json()
    assert data["message"] == "Document uploaded successfully"

    doc = data["document"]
    assert "id" in doc
    assert doc["filename"] == "data-structures.pdf"
    assert doc["content_type"] == "application/pdf"
    assert doc["size_bytes"] == len(sample_pdf_content)
    assert "uploaded_at" in doc

    # Verify physical file existence in temporary storage
    stored_path = temp_document_service.upload_dir / f"{doc['id']}.pdf"
    assert stored_path.exists()
    assert stored_path.read_bytes() == sample_pdf_content

    # Internal stored_filename must not be exposed in the response
    assert "stored_filename" not in doc


def test_upload_rejects_non_pdf_extension(temp_document_service, sample_pdf_content):
    """Verify rejection when filename lacks a .pdf extension."""
    files = {
        "file": ("notes.txt", BytesIO(sample_pdf_content), "text/plain")
    }
    response = client.post("/api/documents/upload", files=files)

    assert response.status_code == 400
    assert "pdf" in response.json()["detail"].lower()


def test_upload_rejects_invalid_pdf_signature(temp_document_service):
    """Verify rejection when file content does not start with %PDF- header."""
    fake_content = b"This is plain text pretending to be a PDF"
    files = {
        "file": ("corrupt.pdf", BytesIO(fake_content), "application/pdf")
    }
    response = client.post("/api/documents/upload", files=files)

    assert response.status_code == 400
    assert "%pdf-" in response.json()["detail"].lower()

    # Ensure no file was left on disk
    assert len(list(temp_document_service.upload_dir.glob("*.pdf"))) == 0


def test_upload_rejects_empty_file(temp_document_service):
    """Verify rejection when uploaded file is empty (0 bytes)."""
    files = {
        "file": ("empty.pdf", BytesIO(b""), "application/pdf")
    }
    response = client.post("/api/documents/upload", files=files)

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_upload_rejects_oversized_file(tmp_path: Path):
    """Verify rejection (HTTP 413) when file exceeds the configured maximum size."""
    # Create service with tiny 50-byte maximum limit
    tiny_service = DocumentService(
        upload_dir=tmp_path / "uploads",
        metadata_file=tmp_path / "data" / "documents.json",
        max_size_bytes=50,
    )
    app.dependency_overrides[get_document_service] = lambda: tiny_service

    try:
        oversized_content = b"%PDF-1.4 " + (b"A" * 200)
        files = {
            "file": ("large.pdf", BytesIO(oversized_content), "application/pdf")
        }
        response = client.post("/api/documents/upload", files=files)

        assert response.status_code == 413
        assert "exceeds" in response.json()["detail"].lower()

        # Partial file must be deleted upon failure
        assert len(list(tiny_service.upload_dir.glob("*.pdf"))) == 0
    finally:
        app.dependency_overrides.clear()


def test_upload_same_filename_does_not_collide(temp_document_service, sample_pdf_content):
    """Verify that uploading two documents with the identical filename creates distinct records."""
    files1 = {
        "file": ("lecture.pdf", BytesIO(sample_pdf_content), "application/pdf")
    }
    files2 = {
        "file": ("lecture.pdf", BytesIO(sample_pdf_content), "application/pdf")
    }

    res1 = client.post("/api/documents/upload", files=files1)
    res2 = client.post("/api/documents/upload", files=files2)

    assert res1.status_code == 201
    assert res2.status_code == 201

    id1 = res1.json()["document"]["id"]
    id2 = res2.json()["document"]["id"]

    assert id1 != id2
    assert (temp_document_service.upload_dir / f"{id1}.pdf").exists()
    assert (temp_document_service.upload_dir / f"{id2}.pdf").exists()

    list_res = client.get("/api/documents")
    assert list_res.json()["total"] == 2


def test_list_documents_after_uploads(temp_document_service, sample_pdf_content):
    """Verify that uploaded documents appear in the listing."""
    files = {
        "file": ("syllabus.pdf", BytesIO(sample_pdf_content), "application/pdf")
    }
    upload_res = client.post("/api/documents/upload", files=files)
    doc_id = upload_res.json()["document"]["id"]

    list_res = client.get("/api/documents")
    assert list_res.status_code == 200
    data = list_res.json()
    assert data["total"] == 1
    assert data["documents"][0]["id"] == doc_id
    assert data["documents"][0]["filename"] == "syllabus.pdf"


def test_delete_document_success(temp_document_service, sample_pdf_content):
    """Verify successful document deletion removes both the disk file and metadata record."""
    files = {
        "file": ("to_delete.pdf", BytesIO(sample_pdf_content), "application/pdf")
    }
    upload_res = client.post("/api/documents/upload", files=files)
    doc_id = upload_res.json()["document"]["id"]

    stored_file = temp_document_service.upload_dir / f"{doc_id}.pdf"
    assert stored_file.exists()

    delete_res = client.delete(f"/api/documents/{doc_id}")
    assert delete_res.status_code == 200
    assert delete_res.json() == {
        "message": "Document deleted successfully",
        "document_id": doc_id,
    }

    # Verify physical file and metadata are removed
    assert not stored_file.exists()

    list_res = client.get("/api/documents")
    assert list_res.json()["total"] == 0


def test_delete_nonexistent_document(temp_document_service):
    """Verify deleting a non-existent document ID returns HTTP 404."""
    response = client.delete("/api/documents/non_existent_id_999")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_corrupted_metadata_returns_500(temp_document_service):
    """Verify corrupted metadata returns HTTP 500 without leaking file paths or resetting data."""
    # Write invalid JSON directly to the metadata file
    temp_document_service.metadata_file.write_text("{ corrupt json data :::", encoding="utf-8")

    response = client.get("/api/documents")
    assert response.status_code == 500
    assert "corrupted" in response.json()["detail"].lower()

    # Verify the corrupted file was not overwritten or wiped
    assert temp_document_service.metadata_file.exists()


# ==============================================================================
# Document Processing Endpoint Tests (POST /api/documents/{id}/process)
# ==============================================================================


def test_process_document_success(temp_document_service):
    """Verify successful processing of an uploaded document returns summary and persists chunks."""
    pdf_bytes = make_pdf_bytes(["Introduction to Algorithms and Data Structures."])
    files = {"file": ("algorithms.pdf", BytesIO(pdf_bytes), "application/pdf")}
    upload_res = client.post("/api/documents/upload", files=files)
    doc_id = upload_res.json()["document"]["id"]

    process_res = client.post(f"/api/documents/{doc_id}/process")
    assert process_res.status_code == 200
    summary = process_res.json()

    assert summary["message"] == "Document processed successfully"
    assert summary["document_id"] == doc_id
    assert summary["document_name"] == "algorithms.pdf"
    assert summary["total_pages"] == 1
    assert summary["total_chunks"] == 1
    assert summary["total_characters"] > 0

    # Verify chunk persistence on disk
    chunk_file = temp_document_service.chunks_dir / f"{doc_id}.json"
    assert chunk_file.exists()

    chunks = temp_document_service.processing_service.get_chunks(doc_id)
    assert len(chunks) == 1
    assert chunks[0].document_id == doc_id
    assert chunks[0].document_name == "algorithms.pdf"
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert "Algorithms" in chunks[0].text


def test_process_document_repeated_replaces_cleanly(temp_document_service):
    """Verify that re-processing a document safely replaces chunks without duplication."""
    pdf_bytes = make_pdf_bytes(["Discrete Mathematics and Graph Theory."])
    files = {"file": ("discrete_math.pdf", BytesIO(pdf_bytes), "application/pdf")}
    upload_res = client.post("/api/documents/upload", files=files)
    doc_id = upload_res.json()["document"]["id"]

    res1 = client.post(f"/api/documents/{doc_id}/process")
    assert res1.status_code == 200
    assert res1.json()["total_chunks"] == 1

    # Re-process
    res2 = client.post(f"/api/documents/{doc_id}/process")
    assert res2.status_code == 200
    assert res2.json()["total_chunks"] == 1

    chunks = temp_document_service.processing_service.get_chunks(doc_id)
    assert len(chunks) == 1


def test_process_unknown_document_id_returns_404(temp_document_service):
    """Verify processing an unknown document ID returns HTTP 404."""
    response = client.post("/api/documents/unknown-id-8888/process")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_process_missing_stored_file_returns_404(temp_document_service):
    """Verify that if the physical file is missing from disk, processing returns HTTP 404."""
    pdf_bytes = make_pdf_bytes(["Sample text."])
    files = {"file": ("test.pdf", BytesIO(pdf_bytes), "application/pdf")}
    upload_res = client.post("/api/documents/upload", files=files)
    doc_id = upload_res.json()["document"]["id"]

    # Delete physical file
    stored_file = temp_document_service.upload_dir / f"{doc_id}.pdf"
    stored_file.unlink()

    response = client.post(f"/api/documents/{doc_id}/process")
    assert response.status_code == 404
    assert "missing" in response.json()["detail"].lower()


def test_process_textless_pdf_returns_422(temp_document_service):
    """Verify that a document containing only blank pages returns HTTP 422."""
    pdf_bytes = make_pdf_bytes(["", "   "])
    files = {"file": ("blank.pdf", BytesIO(pdf_bytes), "application/pdf")}
    upload_res = client.post("/api/documents/upload", files=files)
    doc_id = upload_res.json()["document"]["id"]

    response = client.post(f"/api/documents/{doc_id}/process")
    assert response.status_code == 422
    assert "no extractable text" in response.json()["detail"].lower()


def test_process_encrypted_pdf_returns_400(temp_document_service):
    """Verify that attempting to process an encrypted PDF returns HTTP 400."""
    pdf_bytes = make_pdf_bytes(["Confidential Research"], password="secure_password")
    files = {"file": ("encrypted.pdf", BytesIO(pdf_bytes), "application/pdf")}
    upload_res = client.post("/api/documents/upload", files=files)
    doc_id = upload_res.json()["document"]["id"]

    response = client.post(f"/api/documents/{doc_id}/process")
    assert response.status_code == 400
    assert "encrypted" in response.json()["detail"].lower()


def test_process_corrupted_pdf_returns_400(temp_document_service):
    """Verify that attempting to process a corrupted PDF file returns HTTP 400."""
    pdf_bytes = make_pdf_bytes(["Normal initial content"])
    files = {"file": ("valid.pdf", BytesIO(pdf_bytes), "application/pdf")}
    upload_res = client.post("/api/documents/upload", files=files)
    doc_id = upload_res.json()["document"]["id"]

    # Corrupt the physical file after upload
    stored_file = temp_document_service.upload_dir / f"{doc_id}.pdf"
    stored_file.write_bytes(b"%PDF-1.4 but then completely broken binary junk >>>>>")

    response = client.post(f"/api/documents/{doc_id}/process")
    assert response.status_code == 400
    assert "failed" in response.json()["detail"].lower()


def test_delete_processed_document_removes_both_pdf_and_chunks(temp_document_service):
    """Verify that deleting a processed document removes both the stored PDF and chunk JSON file."""
    pdf_bytes = make_pdf_bytes(["Operating Systems lecture notes on Virtual Memory."])
    files = {"file": ("os_notes.pdf", BytesIO(pdf_bytes), "application/pdf")}
    upload_res = client.post("/api/documents/upload", files=files)
    assert upload_res.status_code == 201
    doc_id = upload_res.json()["document"]["id"]

    # Process the document to generate chunks
    process_res = client.post(f"/api/documents/{doc_id}/process")
    assert process_res.status_code == 200

    stored_pdf = temp_document_service.upload_dir / f"{doc_id}.pdf"
    stored_chunks = temp_document_service.chunks_dir / f"{doc_id}.json"
    assert stored_pdf.exists()
    assert stored_chunks.exists()

    # Delete the document
    delete_res = client.delete(f"/api/documents/{doc_id}")
    assert delete_res.status_code == 200

    # Verify both files are removed
    assert not stored_pdf.exists()
    assert not stored_chunks.exists()

    # Verify manifest reflects deletion
    list_res = client.get("/api/documents")
    assert list_res.json()["total"] == 0


def test_delete_unprocessed_document_succeeds_when_no_chunks_exist(temp_document_service, sample_pdf_content):
    """Verify that deleting an unprocessed document succeeds safely when no chunk file exists."""
    files = {"file": ("unprocessed.pdf", BytesIO(sample_pdf_content), "application/pdf")}
    upload_res = client.post("/api/documents/upload", files=files)
    assert upload_res.status_code == 201
    doc_id = upload_res.json()["document"]["id"]

    stored_pdf = temp_document_service.upload_dir / f"{doc_id}.pdf"
    stored_chunks = temp_document_service.chunks_dir / f"{doc_id}.json"
    assert stored_pdf.exists()
    assert not stored_chunks.exists()

    delete_res = client.delete(f"/api/documents/{doc_id}")
    assert delete_res.status_code == 200
    assert not stored_pdf.exists()
    assert not stored_chunks.exists()

    list_res = client.get("/api/documents")
    assert list_res.json()["total"] == 0


def test_failed_or_invalid_deletion_does_not_remove_unrelated_files(temp_document_service):
    """Verify that a failed or invalid deletion does not remove unrelated documents or chunks."""
    pdf_bytes1 = make_pdf_bytes(["First document text."])
    pdf_bytes2 = make_pdf_bytes(["Second document text."])

    files1 = {"file": ("doc1.pdf", BytesIO(pdf_bytes1), "application/pdf")}
    res1 = client.post("/api/documents/upload", files=files1)
    doc1_id = res1.json()["document"]["id"]

    files2 = {"file": ("doc2.pdf", BytesIO(pdf_bytes2), "application/pdf")}
    res2 = client.post("/api/documents/upload", files=files2)
    doc2_id = res2.json()["document"]["id"]

    # Process doc2 to generate chunk file
    process_res = client.post(f"/api/documents/{doc2_id}/process")
    assert process_res.status_code == 200

    doc1_pdf = temp_document_service.upload_dir / f"{doc1_id}.pdf"
    doc2_pdf = temp_document_service.upload_dir / f"{doc2_id}.pdf"
    doc2_chunks = temp_document_service.chunks_dir / f"{doc2_id}.json"

    assert doc1_pdf.exists()
    assert doc2_pdf.exists()
    assert doc2_chunks.exists()

    # Attempt deletion with invalid / non-existent document ID
    delete_res = client.delete("/api/documents/non_existent_invalid_doc_id_9999")
    assert delete_res.status_code == 404

    # Verify unrelated files remain intact
    assert doc1_pdf.exists()
    assert doc2_pdf.exists()
    assert doc2_chunks.exists()

    list_res = client.get("/api/documents")
    assert list_res.json()["total"] == 2


def test_document_cannot_be_processed_after_deletion(temp_document_service):
    """Verify that a document cannot be processed after successful deletion."""
    pdf_bytes = make_pdf_bytes(["Important academic paper contents."])
    files = {"file": ("paper.pdf", BytesIO(pdf_bytes), "application/pdf")}
    upload_res = client.post("/api/documents/upload", files=files)
    doc_id = upload_res.json()["document"]["id"]

    # Delete the document
    delete_res = client.delete(f"/api/documents/{doc_id}")
    assert delete_res.status_code == 200

    # Attempt to process the deleted document
    process_res = client.post(f"/api/documents/{doc_id}/process")
    assert process_res.status_code == 404
    assert "not found" in process_res.json()["detail"].lower()

    # Verify no chunk file was created
    stored_chunks = temp_document_service.chunks_dir / f"{doc_id}.json"
    assert not stored_chunks.exists()


def test_delete_indexed_document_removes_pdf_chunks_manifest_and_vectors(temp_document_service):
    """Verify that deleting an indexed document cleans up PDF, chunk JSON, manifest, and ChromaDB vectors."""
    pdf_bytes = make_pdf_bytes(["Advanced Computer Architecture on Pipelining."])
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("arch.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    doc_id = upload_res.json()["document"]["id"]

    # Process and index
    proc_res = client.post(f"/api/documents/{doc_id}/process")
    assert proc_res.status_code == 200
    idx_res = client.post(f"/api/documents/{doc_id}/index")
    assert idx_res.status_code == 200

    stored_pdf = temp_document_service.upload_dir / f"{doc_id}.pdf"
    stored_chunks = temp_document_service.chunks_dir / f"{doc_id}.json"
    vector_store = temp_document_service.vector_store

    assert stored_pdf.exists()
    assert stored_chunks.exists()
    assert len(vector_store.get_document_chunk_ids(doc_id)) >= 1

    # Delete document
    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json() == {
        "message": "Document deleted successfully",
        "document_id": doc_id,
    }

    # Verify everything is cleaned up
    assert not stored_pdf.exists()
    assert not stored_chunks.exists()
    assert len(vector_store.get_document_chunk_ids(doc_id)) == 0
    assert client.get("/api/documents").json()["total"] == 0


def test_delete_indexed_document_preserves_other_documents_and_vectors(temp_document_service):
    """Verify that deleting one indexed document leaves other documents and their vectors intact."""
    pdf1 = make_pdf_bytes(["First document text on databases."])
    pdf2 = make_pdf_bytes(["Second document text on networks."])

    res1 = client.post("/api/documents/upload", files={"file": ("db.pdf", BytesIO(pdf1), "application/pdf")})
    doc1_id = res1.json()["document"]["id"]
    client.post(f"/api/documents/{doc1_id}/process")
    client.post(f"/api/documents/{doc1_id}/index")

    res2 = client.post("/api/documents/upload", files={"file": ("net.pdf", BytesIO(pdf2), "application/pdf")})
    doc2_id = res2.json()["document"]["id"]
    client.post(f"/api/documents/{doc2_id}/process")
    client.post(f"/api/documents/{doc2_id}/index")

    vector_store = temp_document_service.vector_store
    assert len(vector_store.get_document_chunk_ids(doc1_id)) >= 1
    assert len(vector_store.get_document_chunk_ids(doc2_id)) >= 1
    total_before = vector_store.count()

    # Delete doc1
    del_res = client.delete(f"/api/documents/{doc1_id}")
    assert del_res.status_code == 200

    # Verify doc1 is gone, doc2 vectors and files remain untouched
    assert len(vector_store.get_document_chunk_ids(doc1_id)) == 0
    assert len(vector_store.get_document_chunk_ids(doc2_id)) >= 1
    assert (temp_document_service.upload_dir / f"{doc2_id}.pdf").exists()
    assert (temp_document_service.chunks_dir / f"{doc2_id}.json").exists()
    assert client.get("/api/documents").json()["total"] == 1


def test_reindex_and_delete_leaves_no_vectors(temp_document_service):
    """Verify that re-indexing and then deleting a document cleans up all vectors."""
    pdf = make_pdf_bytes(["Initial content."])
    upload_res = client.post("/api/documents/upload", files={"file": ("test.pdf", BytesIO(pdf), "application/pdf")})
    doc_id = upload_res.json()["document"]["id"]

    client.post(f"/api/documents/{doc_id}/process")
    client.post(f"/api/documents/{doc_id}/index")
    # Re-index
    client.post(f"/api/documents/{doc_id}/index")

    vector_store = temp_document_service.vector_store
    assert len(vector_store.get_document_chunk_ids(doc_id)) >= 1

    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert len(vector_store.get_document_chunk_ids(doc_id)) == 0


def test_delete_document_vector_store_failure_aborts_without_deleting_files(temp_document_service):
    """Verify that if ChromaDB vector cleanup fails, the deletion aborts without removing files or manifest entry."""
    pdf = make_pdf_bytes(["Critical research paper."])
    upload_res = client.post("/api/documents/upload", files={"file": ("paper.pdf", BytesIO(pdf), "application/pdf")})
    doc_id = upload_res.json()["document"]["id"]

    client.post(f"/api/documents/{doc_id}/process")
    client.post(f"/api/documents/{doc_id}/index")

    stored_pdf = temp_document_service.upload_dir / f"{doc_id}.pdf"
    stored_chunks = temp_document_service.chunks_dir / f"{doc_id}.json"

    # Mock vector store deletion to raise an error
    with patch.object(
        temp_document_service.vector_store,
        "delete_document_vectors",
        side_effect=VectorPersistenceError("ChromaDB driver error"),
    ):
        del_res = client.delete(f"/api/documents/{doc_id}")
        assert del_res.status_code == 500
        assert "error occurred" in del_res.json()["detail"].lower()

    # Files and manifest must NOT have been deleted
    assert stored_pdf.exists()
    assert stored_chunks.exists()
    assert client.get("/api/documents").json()["total"] == 1


def test_delete_document_filesystem_failure_can_be_safely_retried(temp_document_service):
    """Verify that if filesystem unlinking fails after vector deletion, retrying deletion succeeds idempotently."""
    pdf = make_pdf_bytes(["Test document"])
    upload_res = client.post("/api/documents/upload", files={"file": ("doc.pdf", BytesIO(pdf), "application/pdf")})
    doc_id = upload_res.json()["document"]["id"]

    client.post(f"/api/documents/{doc_id}/process")
    client.post(f"/api/documents/{doc_id}/index")

    stored_pdf = temp_document_service.upload_dir / f"{doc_id}.pdf"
    assert stored_pdf.exists()

    # Simulate filesystem lock on unlinking
    with patch.object(Path, "unlink", side_effect=OSError("Windows file lock error")):
        del_res1 = client.delete(f"/api/documents/{doc_id}")
        assert del_res1.status_code == 500
        assert "error occurred" in del_res1.json()["detail"].lower()

    # Manifest still lists document
    assert client.get("/api/documents").json()["total"] == 1

    # Retry without lock: deletion succeeds cleanly
    del_res2 = client.delete(f"/api/documents/{doc_id}")
    assert del_res2.status_code == 200
    assert not stored_pdf.exists()
    assert client.get("/api/documents").json()["total"] == 0


def test_document_lifecycle_postgresql_synchronization(temp_document_service):
    """Verify that upload, process, index, and delete faithfully update DocumentModel in database."""
    db = temp_document_service.db_session
    pdf = make_pdf_bytes(["Page one content.", "Page two content."])

    # 1. Upload
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("sync-test.pdf", BytesIO(pdf), "application/pdf")},
    )
    assert upload_res.status_code == 201
    doc_id = upload_res.json()["document"]["id"]

    # Verify DocumentModel created in DB
    db_doc = db.get(DocumentModel, doc_id)
    assert db_doc is not None
    assert db_doc.id == doc_id
    assert db_doc.filename == "sync-test.pdf"
    assert db_doc.processing_status == "pending"
    assert db_doc.indexing_status == "pending"
    assert db_doc.total_pages == 0
    assert db_doc.total_chunks == 0

    # 2. Process
    proc_res = client.post(f"/api/documents/{doc_id}/process")
    assert proc_res.status_code == 200
    db.refresh(db_doc)
    assert db_doc.processing_status == "completed"
    assert db_doc.total_pages == 2
    assert db_doc.total_chunks > 0

    # 3. Index
    idx_res = client.post(f"/api/documents/{doc_id}/index")
    assert idx_res.status_code == 200
    db.refresh(db_doc)
    assert db_doc.indexing_status == "completed"

    # 4. Delete
    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    db.expire_all()
    assert db.get(DocumentModel, doc_id) is None


def test_upload_compensating_rollback_on_database_error(temp_document_service, sample_pdf_content):
    """Verify that if database persistence fails on upload, stored PDF and manifest entry are rolled back."""
    with patch.object(temp_document_service.db_session, "commit", side_effect=RuntimeError("DB Commit Crash")):
        files = {"file": ("crash-doc.pdf", BytesIO(sample_pdf_content), "application/pdf")}
        response = client.post("/api/documents/upload", files=files)
        assert response.status_code == 500
        assert "database error" in response.json()["detail"].lower()

    # Verify no file left on disk
    assert len(list(temp_document_service.upload_dir.glob("*.pdf"))) == 0
    # Verify no entry in manifest
    assert client.get("/api/documents").json()["total"] == 0




