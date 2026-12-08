"""Full-Stack End-to-End Integration Flow Tests for VidyaAI.

Validates the complete academic RAG lifecycle:
  1. PDF Upload -> 2. Text Extraction & Chunking -> 3. Vector Store Indexing
  -> 4. PostgreSQL Record Creation -> 5. Study Session Creation -> 6. Session Attachment
  -> 7. Grounded QA Retrieval -> 8. Message & Citation Persistence -> 9. Session Detachment
  -> 10. Library Preservation -> 11. Permanent Library Deletion -> 12. Full Cleanup.

Also verifies strict multi-session document isolation (Session A / PDF A vs Session B / PDF B).
"""

from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
import pymupdf
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.db.database import Base, get_db
from app.main import app
from app.models.citation import CitationModel
from app.models.conversation import ConversationModel
from app.models.conversation_document import ConversationDocumentModel
from app.models.document import DocumentModel
from app.models.message import MessageModel
from app.rag.embeddings import FakeEmbeddingService, get_embedding_service
from app.rag.vectorstore import VectorStoreService, get_vector_store_service
from app.schemas.answer import AskResponse, CitationItem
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


def make_sample_pdf(title: str, paragraphs: list[str]) -> bytes:
    """Helper generating in-memory PDF with real PyMuPDF text pages."""
    doc = pymupdf.open()
    for text in paragraphs:
        page = doc.new_page()
        page.insert_text((50, 50), f"{title}\n\n{text}")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture
def e2e_environment(tmp_path: Path):
    """Isolated environment with temporary disk directories, ChromaDB, and SQLite DB."""
    upload_dir = tmp_path / "uploads"
    metadata_file = tmp_path / "data" / "documents.json"
    chunks_dir = tmp_path / "data" / "chunks"
    chroma_dir = tmp_path / "data" / "chroma"

    # Vector store with deterministic fake embeddings
    vector_store = VectorStoreService(
        persist_dir=chroma_dir,
        collection_name="e2e_test_chunks",
        dimension=384,
    )
    fake_embeddings = FakeEmbeddingService(dimension=384)

    # Document services
    doc_service = DocumentService(
        upload_dir=upload_dir,
        metadata_file=metadata_file,
        max_size_bytes=10 * 1024 * 1024,
        chunks_dir=chunks_dir,
        vector_store_service=vector_store,
    )
    proc_service = DocumentProcessingService(
        document_service=doc_service,
        chunks_dir=chunks_dir,
    )
    idx_service = DocumentIndexingService(
        document_service=doc_service,
        embedding_service=fake_embeddings,
        vector_store_service=vector_store,
        chunks_dir=chunks_dir,
    )

    # Isolated database with enforced foreign keys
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

    # Register FastAPI overrides
    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_document_processing_service] = lambda: proc_service
    app.dependency_overrides[get_document_indexing_service] = lambda: idx_service
    app.dependency_overrides[get_vector_store_service] = lambda: vector_store
    app.dependency_overrides[get_embedding_service] = lambda: fake_embeddings
    app.dependency_overrides[get_db] = lambda: db_session

    env_data = {
        "db": db_session,
        "doc_service": doc_service,
        "vector_store": vector_store,
        "upload_dir": upload_dir,
        "chunks_dir": chunks_dir,
    }

    yield env_data

    app.dependency_overrides.clear()
    db_session.close()
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_complete_12_step_academic_rag_flow(e2e_environment):
    """Executes the complete 12-step academic RAG lifecycle end-to-end."""
    db: Session = e2e_environment["db"]
    upload_dir: Path = e2e_environment["upload_dir"]
    chunks_dir: Path = e2e_environment["chunks_dir"]
    vector_store: VectorStoreService = e2e_environment["vector_store"]

    # -------------------------------------------------------------------------
    # Step 1: Upload PDF A
    # -------------------------------------------------------------------------
    pdf_content = make_sample_pdf(
        "Database Systems",
        [
            "ACID properties guarantee atomic and durable transactions in relational databases.",
            "Write-ahead logging (WAL) ensures durability before changes are committed.",
        ],
    )
    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("database_systems.pdf", BytesIO(pdf_content), "application/pdf")},
    )
    assert upload_resp.status_code == 201
    doc_a_id = upload_resp.json()["document"]["id"]
    assert doc_a_id is not None

    # -------------------------------------------------------------------------
    # Step 2: Process and Index PDF A
    # -------------------------------------------------------------------------
    proc_resp = client.post(f"/api/documents/{doc_a_id}/process")
    assert proc_resp.status_code == 200
    assert proc_resp.json()["total_pages"] == 2
    assert proc_resp.json()["total_chunks"] >= 2

    idx_resp = client.post(f"/api/documents/{doc_a_id}/index")
    assert idx_resp.status_code == 200
    assert idx_resp.json()["chunks_indexed"] >= 2

    # -------------------------------------------------------------------------
    # Step 3: Verify PostgreSQL record created and updated
    # -------------------------------------------------------------------------
    doc_record = db.get(DocumentModel, doc_a_id)
    assert doc_record is not None
    assert doc_record.filename == "database_systems.pdf"
    assert doc_record.processing_status == "completed"
    assert doc_record.indexing_status == "completed"
    assert doc_record.total_pages == 2
    assert doc_record.total_chunks >= 2

    # -------------------------------------------------------------------------
    # Step 4: Create Study Session A
    # -------------------------------------------------------------------------
    conv_resp = client.post("/api/conversations", json={"title": "Database Prep"})
    assert conv_resp.status_code == 201
    session_a_id = conv_resp.json()["id"]

    # -------------------------------------------------------------------------
    # Step 5: Attach PDF A to Session A
    # -------------------------------------------------------------------------
    attach_resp = client.post(
        f"/api/conversations/{session_a_id}/documents",
        json={"document_id": doc_a_id},
    )
    assert attach_resp.status_code == 200
    assert attach_resp.json()["id"] == doc_a_id

    # Verify junction table
    assoc = db.get(ConversationDocumentModel, (session_a_id, doc_a_id))
    assert assoc is not None

    # -------------------------------------------------------------------------
    # Step 6 & 7: Ask question & Verify retrieval from PDF A
    # -------------------------------------------------------------------------
    # Mock LLM generation service to return deterministic grounded answer
    mock_answer = AskResponse(
        question="What are ACID properties?",
        answer="ACID properties guarantee atomic transactions with write-ahead logging.",
        retrieved_chunks_count=2,
        insufficient_evidence=False,
        citations=[
            CitationItem(
                source_id="S1",
                document_id=doc_a_id,
                document_name="database_systems.pdf",
                page_number=1,
                chunk_id=f"{doc_a_id}_p1_c0",
                excerpt="ACID properties guarantee atomic and durable transactions.",
            )
        ],
    )

    with patch(
        "app.services.answer_generation_service.AnswerGenerationService.generate_answer",
        return_value=mock_answer,
    ):
        ask_resp = client.post(
            "/api/ask",
            json={
                "question": "What are ACID properties?",
                "conversation_id": session_a_id,
                "top_k": 3,
            },
        )
        assert ask_resp.status_code == 200
        data = ask_resp.json()
        assert data["conversation_id"] == session_a_id
        assert data["user_message_id"] is not None
        assert data["assistant_message_id"] is not None
        assert len(data["citations"]) == 1
        assert data["citations"][0]["document_id"] == doc_a_id
        assert data["citations"][0]["page_number"] == 1

    # -------------------------------------------------------------------------
    # Step 8: Verify persisted messages and citations in PostgreSQL
    # -------------------------------------------------------------------------
    db.expire_all()
    user_msg = db.get(MessageModel, data["user_message_id"])
    asst_msg = db.get(MessageModel, data["assistant_message_id"])
    assert user_msg is not None
    assert user_msg.role == "user"
    assert user_msg.content == "What are ACID properties?"

    assert asst_msg is not None
    assert asst_msg.role == "assistant"
    assert len(asst_msg.citations) == 1
    assert asst_msg.citations[0].document_id == doc_a_id
    assert asst_msg.citations[0].page_number == 1

    # -------------------------------------------------------------------------
    # Step 9: Detach PDF A from Session A
    # -------------------------------------------------------------------------
    detach_resp = client.delete(f"/api/conversations/{session_a_id}/documents/{doc_a_id}")
    assert detach_resp.status_code == 204

    # Verify junction row deleted, but conversation and messages intact
    db.expire_all()
    assert db.get(ConversationDocumentModel, (session_a_id, doc_a_id)) is None
    assert db.get(ConversationModel, session_a_id) is not None
    assert db.get(MessageModel, data["assistant_message_id"]) is not None

    # -------------------------------------------------------------------------
    # Step 10: Verify PDF A remains intact in document library
    # -------------------------------------------------------------------------
    lib_resp = client.get("/api/documents")
    assert lib_resp.status_code == 200
    doc_ids_in_lib = [d["id"] for d in lib_resp.json()["documents"]]
    assert doc_a_id in doc_ids_in_lib

    # -------------------------------------------------------------------------
    # Step 11: Permanently delete PDF A from library
    # -------------------------------------------------------------------------
    del_resp = client.delete(f"/api/documents/{doc_a_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["document_id"] == doc_a_id

    # -------------------------------------------------------------------------
    # Step 12: Verify full cleanup across PostgreSQL, filesystem, and ChromaDB
    # -------------------------------------------------------------------------
    db.expire_all()
    # PostgreSQL DocumentModel deleted
    assert db.get(DocumentModel, doc_a_id) is None
    # Citations referencing deleted document cascaded
    citations_remaining = db.execute(
        select(CitationModel).where(CitationModel.document_id == doc_a_id)
    ).scalars().all()
    assert len(citations_remaining) == 0

    # Filesystem: PDF and chunk files removed
    pdf_file = upload_dir / f"{doc_a_id}.pdf"
    chunk_file = chunks_dir / f"{doc_a_id}.json"
    assert not pdf_file.exists()
    assert not chunk_file.exists()

    # ChromaDB: vectors removed
    remaining_chunk_ids = vector_store.get_document_chunk_ids(doc_a_id)
    assert len(remaining_chunk_ids) == 0


def test_multi_session_strict_document_isolation(e2e_environment):
    """Verify that two concurrent sessions with different documents maintain strict isolation."""
    db: Session = e2e_environment["db"]

    # 1. Upload & index Document A (Algorithms)
    pdf_a = make_sample_pdf("Algorithms", ["Binary search runs in O(log n) logarithmic time complexity."])
    doc_a_res = client.post("/api/documents/upload", files={"file": ("algorithms.pdf", BytesIO(pdf_a), "application/pdf")})
    doc_a_id = doc_a_res.json()["document"]["id"]
    client.post(f"/api/documents/{doc_a_id}/process")
    client.post(f"/api/documents/{doc_a_id}/index")

    # 2. Upload & index Document B (Biology)
    pdf_b = make_sample_pdf("Cell Biology", ["Mitochondria are the powerhouse organelles of eukaryotic cells."])
    doc_b_res = client.post("/api/documents/upload", files={"file": ("biology.pdf", BytesIO(pdf_b), "application/pdf")})
    doc_b_id = doc_b_res.json()["document"]["id"]
    client.post(f"/api/documents/{doc_b_id}/process")
    client.post(f"/api/documents/{doc_b_id}/index")

    # 3. Create Session A (attach Doc A) and Session B (attach Doc B)
    conv_a_id = client.post("/api/conversations", json={"title": "CS Study"}).json()["id"]
    client.post(f"/api/conversations/{conv_a_id}/documents", json={"document_id": doc_a_id})

    conv_b_id = client.post("/api/conversations", json={"title": "Bio Study"}).json()["id"]
    client.post(f"/api/conversations/{conv_b_id}/documents", json={"document_id": doc_b_id})

    # 4. Verify Document Isolation in Retrieval:
    # Query Session A for Biology topic: must NOT retrieve from Document B!
    with patch(
        "app.services.answer_generation_service.AnswerGenerationService.generate_answer",
        side_effect=lambda req: AskResponse(
            question=req.question,
            answer="Answer generated",
            retrieved_chunks_count=1,
            insufficient_evidence=False,
            citations=[
                CitationItem(
                    source_id="S1",
                    document_id=req.document_ids[0],
                    document_name="doc.pdf",
                    page_number=1,
                    chunk_id=f"{req.document_ids[0]}_p1_c0",
                    excerpt="excerpt",
                )
            ] if req.document_ids else [],
        ),
    ):
        # Ask question in Session A: chunks passed to generate_answer must belong ONLY to doc_a_id
        res_a = client.post(
            "/api/ask",
            json={"question": "What is binary search?", "conversation_id": conv_a_id},
        )
        assert res_a.status_code == 200
        for cit in res_a.json()["citations"]:
            assert cit["document_id"] == doc_a_id
            assert cit["document_id"] != doc_b_id

        # Ask question in Session B: chunks passed to generate_answer must belong ONLY to doc_b_id
        res_b = client.post(
            "/api/ask",
            json={"question": "What is mitochondria?", "conversation_id": conv_b_id},
        )
        assert res_b.status_code == 200
        for cit in res_b.json()["citations"]:
            assert cit["document_id"] == doc_b_id
            assert cit["document_id"] != doc_a_id

    # 5. Clean up
    client.delete(f"/api/documents/{doc_a_id}")
    client.delete(f"/api/documents/{doc_b_id}")
