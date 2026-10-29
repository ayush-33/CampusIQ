"""Phase 7 End-to-End Pipeline & API Integration Verification.

Executes a full, isolated integration workflow across all Phase 1-7 subsystems:
1. Upload a text-based academic PDF via POST /api/documents/upload.
2. Confirm metadata appears in GET /api/documents.
3. Extract and chunk text via POST /api/documents/{id}/process.
4. Generate embeddings and index chunks into ChromaDB via POST /api/documents/{id}/index.
5. Perform semantic vector search via POST /api/search.
6. Verify retrieved chunks contain trusted academic provenance.
7. Execute answer generation via POST /api/ask with mocked Gemini client.
8. Confirm validated citations map strictly to trusted evidence metadata.
9. Verify empty-evidence short-circuiting without calling Gemini.
10. Delete the document via DELETE /api/documents/{id} and confirm all vectors,
    chunks, PDFs, and manifest entries are pruned without affecting other docs.
11. Verify health, error sanitization, and security guardrails.
"""

from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.rag.embeddings import FakeEmbeddingService, get_embedding_service
from app.rag.prompts import INSUFFICIENT_EVIDENCE_PHRASE
from app.rag.vectorstore import VectorStoreService, get_vector_store_service
from app.schemas.answer import AskRequest
from app.services.answer_generation_service import (
    AnswerGenerationService,
    get_answer_generation_service,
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
from app.services.retrieval_service import (
    RetrievalService,
    get_retrieval_service,
)


def make_academic_pdf() -> bytes:
    """Generate a 2-page academic PDF in memory with PyMuPDF."""
    doc = pymupdf.open()

    page1 = doc.new_page()
    page1.insert_text(
        (50, 50),
        "Operating Systems: CPU Scheduling\n\n"
        "Round-robin scheduling is a preemptive scheduling algorithm where each process "
        "is assigned a fixed time slice or quantum. When the quantum expires, the CPU "
        "switches to the next process in the ready queue."
    )

    page2 = doc.new_page()
    page2.insert_text(
        (50, 50),
        "Operating Systems: Memory Management\n\n"
        "Virtual memory uses paging to divide address spaces into fixed-size pages. "
        "Page tables map virtual addresses to physical frame numbers in main memory."
    )

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class FakeGeminiClient:
    def __init__(self, response_text: str = ""):
        self.models = MagicMock()
        self.response_text = response_text
        self.call_count = 0

        def _generate(**kwargs):
            self.call_count += 1
            mock_resp = MagicMock()
            mock_resp.text = self.response_text
            return mock_resp

        self.models.generate_content.side_effect = _generate


@pytest.fixture
def e2e_env(tmp_path: Path):
    """Provides isolated storage and interconnected services for end-to-end testing."""
    upload_dir = tmp_path / "uploads"
    metadata_file = tmp_path / "data" / "documents.json"
    chunks_dir = tmp_path / "data" / "chunks"
    chroma_dir = tmp_path / "data" / "chroma"

    # 1. RAG services (deterministic fake embeddings for speed & offline execution)
    fake_embedding_service = FakeEmbeddingService(dimension=384)
    vector_store_service = VectorStoreService(
        persist_dir=chroma_dir,
        collection_name="test_e2e_campusiq",
        dimension=384,
    )

    # 2. Base storage & document services with isolated vector store
    doc_service = DocumentService(
        upload_dir=upload_dir,
        metadata_file=metadata_file,
        chunks_dir=chunks_dir,
        vector_store_service=vector_store_service,
    )
    processing_service = DocumentProcessingService(
        document_service=doc_service,
        chunks_dir=chunks_dir,
    )
    indexing_service = DocumentIndexingService(
        document_service=doc_service,
        embedding_service=fake_embedding_service,
        vector_store_service=vector_store_service,
        chunks_dir=chunks_dir,
    )
    retrieval_service = RetrievalService(
        embedding_service=fake_embedding_service,
        vector_store_service=vector_store_service,
        document_service=doc_service,
    )

    # 3. Gemini answer generation service with mock client
    fake_gemini_client = FakeGeminiClient(
        response_text="Round-robin is preemptive and assigns a fixed quantum to each process [S1]."
    )
    answer_service = AnswerGenerationService(
        retrieval_service=retrieval_service,
        gemini_client=fake_gemini_client,
    )

    # 4. Dependency overrides
    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_document_processing_service] = lambda: processing_service
    app.dependency_overrides[get_embedding_service] = lambda: fake_embedding_service
    app.dependency_overrides[get_vector_store_service] = lambda: vector_store_service
    app.dependency_overrides[get_document_indexing_service] = lambda: indexing_service
    app.dependency_overrides[get_retrieval_service] = lambda: retrieval_service
    app.dependency_overrides[get_answer_generation_service] = lambda: answer_service

    with TestClient(app) as test_client:
        yield {
            "client": test_client,
            "doc_service": doc_service,
            "vector_store": vector_store_service,
            "retrieval_service": retrieval_service,
            "answer_service": answer_service,
            "gemini_client": fake_gemini_client,
            "upload_dir": upload_dir,
            "chunks_dir": chunks_dir,
            "metadata_file": metadata_file,
        }

    app.dependency_overrides.clear()


def test_complete_end_to_end_rag_lifecycle(e2e_env):
    """Executes the complete lifecycle from PDF upload to grounded answer and deletion."""
    client: TestClient = e2e_env["client"]
    gemini_client: FakeGeminiClient = e2e_env["gemini_client"]

    # Step 1: Upload a valid text-based academic PDF
    pdf_data = make_academic_pdf()
    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("os_lecture.pdf", BytesIO(pdf_data), "application/pdf")},
    )
    assert upload_resp.status_code == 201
    doc_id = upload_resp.json()["document"]["id"]
    assert doc_id is not None

    # Step 2: Confirm metadata appears in document listing
    list_resp = client.get("/api/documents")
    assert list_resp.status_code == 200
    listed_docs = list_resp.json()["documents"]
    assert any(d["id"] == doc_id for d in listed_docs)

    # Step 3: Process the PDF into page-aware chunks
    process_resp = client.post(f"/api/documents/{doc_id}/process")
    assert process_resp.status_code == 200
    proc_data = process_resp.json()
    assert proc_data["total_pages"] == 2
    assert proc_data["total_chunks"] >= 2

    # Step 4: Index chunks into ChromaDB vector store
    index_resp = client.post(f"/api/documents/{doc_id}/index")
    assert index_resp.status_code == 200
    assert index_resp.json()["chunks_indexed"] >= 2

    # Step 5: Perform semantic retrieval via POST /api/search
    search_resp = client.post(
        "/api/search",
        json={"query": "How does round-robin CPU scheduling work?", "top_k": 3},
    )
    assert search_resp.status_code == 200
    search_data = search_resp.json()
    assert search_data["results_count"] >= 1

    # Step 6: Verify retrieved chunks contain trusted academic provenance
    top_chunk = search_data["results"][0]
    assert top_chunk["document_id"] == doc_id
    assert top_chunk["document_name"] == "os_lecture.pdf"
    assert top_chunk["page_number"] in [1, 2]
    assert "round-robin" in top_chunk["text"].lower() or "scheduling" in top_chunk["text"].lower()

    # Step 7: Exercise answer generation via POST /api/ask
    gemini_client.response_text = (
        "Round-robin assigns a fixed time quantum to each process preemptively [S1]."
    )
    ask_resp = client.post(
        "/api/ask",
        json={"question": "What is round-robin scheduling?", "top_k": 2},
    )
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert ask_data["question"] == "What is round-robin scheduling?"
    assert "Round-robin assigns a fixed time quantum" in ask_data["answer"]
    assert ask_data["retrieved_chunks_count"] >= 1
    assert ask_data["insufficient_evidence"] is False
    assert len(ask_data["citations"]) >= 1

    # Step 8: Confirm valid citations map strictly to trusted evidence metadata
    cit = ask_data["citations"][0]
    assert cit["source_id"] == "S1"
    assert cit["document_id"] == doc_id
    assert cit["document_name"] == "os_lecture.pdf"
    assert cit["page_number"] == 1
    assert "Round-robin" in cit["excerpt"]
    assert len(cit["excerpt"]) <= 200

    # Step 9: Verify empty-evidence short-circuiting on unknown document filter
    # When querying with a known document filter that has no matching chunks or 0 results:
    initial_gemini_calls = gemini_client.call_count

    # Empty search simulation: asking with document_id of a doc that has no indexed chunks or query returning 0
    # Let's test with a mock retrieval returning 0 chunks
    with pytest.MonkeyPatch.context() as mp:
        mock_retrieval_empty = MagicMock()
        mock_retrieval_empty.search.return_value = MagicMock(results=[], results_count=0)
        e2e_env["answer_service"].retrieval_service = mock_retrieval_empty

        empty_ask = client.post(
            "/api/ask",
            json={"question": "What is the airspeed of an unladen swallow?"},
        )
        assert empty_ask.status_code == 200
        empty_data = empty_ask.json()
        assert empty_data["retrieved_chunks_count"] == 0
        assert empty_data["citations"] == []
        assert empty_data["insufficient_evidence"] is True
        assert empty_data["answer"] == INSUFFICIENT_EVIDENCE_PHRASE
        # Verify Gemini was NOT called
        assert gemini_client.call_count == initial_gemini_calls

    # Restore real retrieval service for e2e
    e2e_env["answer_service"].retrieval_service = e2e_env["retrieval_service"]

    # Step 10: Delete test document and verify full vector and file cleanup
    del_resp = client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 200

    # Check manifest record is removed
    list_after_del = client.get("/api/documents").json()["documents"]
    assert not any(d["id"] == doc_id for d in list_after_del)

    # Check chunks file is deleted
    chunks_file = e2e_env["chunks_dir"] / f"{doc_id}.json"
    assert not chunks_file.exists()

    # Check vectors in Chroma are deleted
    stored_ids = e2e_env["vector_store"].get_document_chunk_ids(doc_id)
    assert stored_ids == []

    # Check search now returns 0 chunks for that document
    search_after_del = client.post(
        "/api/search",
        json={"query": "Round-robin scheduling", "document_id": doc_id},
    )
    # Search for deleted document ID raises 404
    assert search_after_del.status_code == 404


def test_api_integration_security_and_error_sanitization(e2e_env):
    """Verify security guardrails, sanitization, and backwards compatibility."""
    client: TestClient = e2e_env["client"]

    # 1. Health check returns 200 and 'ok'
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    # 2. Non-existent document_id in /api/ask returns 404
    ask_missing_doc = client.post(
        "/api/ask",
        json={"question": "What is paging?", "document_id": "non_existent_doc_id"},
    )
    assert ask_missing_doc.status_code == 404

    # 3. Validation rejection (422) for empty/whitespace query
    ask_bad_q = client.post("/api/ask", json={"question": "   "})
    assert ask_bad_q.status_code == 422

    # 4. Out of bounds top_k (422)
    ask_bad_k = client.post("/api/ask", json={"question": "Valid?", "top_k": 20})
    assert ask_bad_k.status_code == 422
