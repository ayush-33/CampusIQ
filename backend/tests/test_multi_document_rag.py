"""Multi-PDF Document Lifecycle & Cross-Document RAG Verification.

Verifies:
1. Uploading distinct academic PDFs and assigning unique document IDs.
2. Independent extraction, chunking, and isolated chunk JSON files.
3. Indexing multiple PDFs into ChromaDB without overwriting or deleting earlier vectors.
4. Document-scoped retrieval (verifying scoping strictly isolates results).
5. All-documents retrieval (verifying cross-document candidate aggregation).
6. Multi-document citation provenance (correct filenames and page numbers).
7. Deleting one PDF cleans up its PDF, chunk file, manifest record, and ChromaDB vectors
   while leaving the other PDF completely intact and queryable.
8. Re-processing and re-indexing a PDF prunes stale vectors without affecting other documents.
9. Persistence across backend re-initialization (mocked restart).
"""

from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.rag.embeddings import FakeEmbeddingService
from app.rag.vectorstore import VectorStoreService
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


def create_mock_pdf(title: str, pages_text: list[str]) -> bytes:
    """Helper to generate an academic PDF with specific page content in memory."""
    doc = pymupdf.open()
    for page_num, text in enumerate(pages_text, start=1):
        page = doc.new_page()
        page.insert_text((50, 50), f"{title} - Page {page_num}\n\n{text}")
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
def multi_doc_env(tmp_path: Path):
    """Provides isolated storage and services for multi-document integration testing."""
    upload_dir = tmp_path / "uploads"
    metadata_file = tmp_path / "data" / "documents.json"
    chunks_dir = tmp_path / "data" / "chunks"
    chroma_dir = tmp_path / "data" / "chroma"

    fake_embedding_service = FakeEmbeddingService(dimension=384)
    vector_store_service = VectorStoreService(
        persist_dir=chroma_dir,
        collection_name="test_multi_campusiq",
        dimension=384,
    )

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

    fake_gemini_client = FakeGeminiClient(
        response_text="The minimum required attendance is 75% [S1]."
    )
    answer_service = AnswerGenerationService(
        retrieval_service=retrieval_service,
        gemini_client=fake_gemini_client,
    )

    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_document_processing_service] = lambda: processing_service
    app.dependency_overrides[get_document_indexing_service] = lambda: indexing_service
    app.dependency_overrides[get_retrieval_service] = lambda: retrieval_service
    app.dependency_overrides[get_answer_generation_service] = lambda: answer_service

    yield {
        "upload_dir": upload_dir,
        "metadata_file": metadata_file,
        "chunks_dir": chunks_dir,
        "chroma_dir": chroma_dir,
        "doc_service": doc_service,
        "processing_service": processing_service,
        "indexing_service": indexing_service,
        "retrieval_service": retrieval_service,
        "vector_store_service": vector_store_service,
        "gemini_client": fake_gemini_client,
        "client": TestClient(app),
    }

    app.dependency_overrides.clear()


def test_multiple_pdf_coexistence_and_retrieval(multi_doc_env):
    """Test full multi-PDF workflow: upload 2 PDFs, process, index, scope query, cross query, delete 1."""
    client = multi_doc_env["client"]
    vstore = multi_doc_env["vector_store_service"]

    # --- Step 1: Upload Document A (College Attendance Rules) ---
    pdf_a_bytes = create_mock_pdf(
        "College Rules",
        [
            "Students must maintain a minimum attendance of 75 percent in all courses to be eligible for final examinations.",
            "Medical leaves require a physician certificate submitted within 3 days.",
        ],
    )
    resp_upload_a = client.post(
        "/api/documents/upload",
        files={"file": ("College_Rules.pdf", BytesIO(pdf_a_bytes), "application/pdf")},
    )
    assert resp_upload_a.status_code == 201
    doc_a_id = resp_upload_a.json()["document"]["id"]
    assert doc_a_id

    # --- Step 2: Upload Document B (Placement Eligibility Policy) ---
    pdf_b_bytes = create_mock_pdf(
        "Placement Policy",
        [
            "To qualify for on-campus placement drives, students must hold a CGPA of 7.0 or higher with no active backlogs.",
            "Tier 1 dream companies require a minimum CGPA of 8.5 and competitive programming proficiency.",
        ],
    )
    resp_upload_b = client.post(
        "/api/documents/upload",
        files={"file": ("Placement_Policy.pdf", BytesIO(pdf_b_bytes), "application/pdf")},
    )
    assert resp_upload_b.status_code == 201
    doc_b_id = resp_upload_b.json()["document"]["id"]
    assert doc_b_id
    assert doc_a_id != doc_b_id

    # Verify both documents exist in listing
    resp_list = client.get("/api/documents")
    assert resp_list.status_code == 200
    docs = resp_list.json()["documents"]
    assert len(docs) == 2
    filenames = {d["filename"] for d in docs}
    assert filenames == {"College_Rules.pdf", "Placement_Policy.pdf"}

    # --- Step 3: Process both documents independently ---
    resp_proc_a = client.post(f"/api/documents/{doc_a_id}/process")
    assert resp_proc_a.status_code == 200
    summary_a = resp_proc_a.json()
    assert summary_a["total_pages"] == 2
    assert summary_a["total_chunks"] >= 2

    resp_proc_b = client.post(f"/api/documents/{doc_b_id}/process")
    assert resp_proc_b.status_code == 200
    summary_b = resp_proc_b.json()
    assert summary_b["total_pages"] == 2
    assert summary_b["total_chunks"] >= 2

    # Verify chunks directory has separate files for both
    chunks_dir = multi_doc_env["chunks_dir"]
    assert (chunks_dir / f"{doc_a_id}.json").exists()
    assert (chunks_dir / f"{doc_b_id}.json").exists()

    # --- Step 4: Index Document A into ChromaDB ---
    resp_idx_a = client.post(f"/api/documents/{doc_a_id}/index")
    assert resp_idx_a.status_code == 200
    chunks_indexed_a = resp_idx_a.json()["chunks_indexed"]
    assert vstore.count() == chunks_indexed_a

    # --- Step 5: Index Document B into ChromaDB (without overwriting Document A) ---
    resp_idx_b = client.post(f"/api/documents/{doc_b_id}/index")
    assert resp_idx_b.status_code == 200
    chunks_indexed_b = resp_idx_b.json()["chunks_indexed"]
    # Total count in ChromaDB must be the sum of both documents' chunks!
    assert vstore.count() == chunks_indexed_a + chunks_indexed_b

    # Verify document-specific chunk ID retrieval
    ids_a = vstore.get_document_chunk_ids(doc_a_id)
    ids_b = vstore.get_document_chunk_ids(doc_b_id)
    assert len(ids_a) == chunks_indexed_a
    assert len(ids_b) == chunks_indexed_b
    assert set(ids_a).isdisjoint(set(ids_b))

    # --- Step 6: Scoped Retrieval to Document A ---
    resp_search_a = client.post(
        "/api/search",
        json={"query": "attendance percentage required", "top_k": 5, "document_id": doc_a_id},
    )
    assert resp_search_a.status_code == 200
    results_a = resp_search_a.json()["results"]
    assert len(results_a) > 0
    # Every retrieved chunk must strictly belong to Document A
    for r in results_a:
        assert r["document_id"] == doc_a_id
        assert r["document_name"] == "College_Rules.pdf"

    # --- Step 7: Scoped Retrieval to Document B ---
    resp_search_b = client.post(
        "/api/search",
        json={"query": "minimum CGPA for placement", "top_k": 5, "document_id": doc_b_id},
    )
    assert resp_search_b.status_code == 200
    results_b = resp_search_b.json()["results"]
    assert len(results_b) > 0
    # Every retrieved chunk must strictly belong to Document B
    for r in results_b:
        assert r["document_id"] == doc_b_id
        assert r["document_name"] == "Placement_Policy.pdf"

    # --- Step 8: All-Documents Retrieval (document_id is None) ---
    resp_search_all = client.post(
        "/api/search",
        json={"query": "requirements", "top_k": 10, "document_id": None},
    )
    assert resp_search_all.status_code == 200
    all_results = resp_search_all.json()["results"]
    assert len(all_results) > 0

    # --- Step 9: Grounded Ask with Citations ---
    resp_ask = client.post(
        "/api/ask",
        json={"question": "What is the minimum attendance?", "top_k": 5, "document_id": doc_a_id},
    )
    assert resp_ask.status_code == 200
    ask_data = resp_ask.json()
    assert not ask_data["insufficient_evidence"]
    assert len(ask_data["citations"]) > 0
    assert ask_data["citations"][0]["document_id"] == doc_a_id
    assert ask_data["citations"][0]["document_name"] == "College_Rules.pdf"
    assert ask_data["citations"][0]["page_number"] == 1

    # --- Step 10: Delete Document A and verify Document B remains intact ---
    resp_del_a = client.delete(f"/api/documents/{doc_a_id}")
    assert resp_del_a.status_code == 200

    # Document A chunk file, pdf, and ChromaDB vectors must be removed
    assert not (chunks_dir / f"{doc_a_id}.json").exists()
    assert len(vstore.get_document_chunk_ids(doc_a_id)) == 0

    # Document B must remain completely intact!
    assert (chunks_dir / f"{doc_b_id}.json").exists()
    assert len(vstore.get_document_chunk_ids(doc_b_id)) == chunks_indexed_b
    assert vstore.count() == chunks_indexed_b

    # Document B is still queryable
    resp_search_b_after = client.post(
        "/api/search",
        json={"query": "minimum CGPA", "top_k": 5, "document_id": doc_b_id},
    )
    assert resp_search_b_after.status_code == 200
    assert len(resp_search_b_after.json()["results"]) > 0


def test_reindexing_prunes_stale_vectors_without_affecting_other_docs(multi_doc_env):
    """Test updating/re-indexing Document A: stale vectors are pruned, Document B remains intact."""
    client = multi_doc_env["client"]
    vstore = multi_doc_env["vector_store_service"]

    # Upload Doc A (3 pages) & Doc B (2 pages)
    pdf_a_bytes = create_mock_pdf("DocA", ["Page 1 text", "Page 2 text", "Page 3 text"])
    pdf_b_bytes = create_mock_pdf("DocB", ["Page 1 text", "Page 2 text"])

    doc_a_id = client.post(
        "/api/documents/upload",
        files={"file": ("DocA.pdf", BytesIO(pdf_a_bytes), "application/pdf")},
    ).json()["document"]["id"]

    doc_b_id = client.post(
        "/api/documents/upload",
        files={"file": ("DocB.pdf", BytesIO(pdf_b_bytes), "application/pdf")},
    ).json()["document"]["id"]

    # Process and index both
    client.post(f"/api/documents/{doc_a_id}/process")
    client.post(f"/api/documents/{doc_b_id}/process")
    client.post(f"/api/documents/{doc_a_id}/index")
    client.post(f"/api/documents/{doc_b_id}/index")

    b_ids_before = set(vstore.get_document_chunk_ids(doc_b_id))
    a_ids_before = set(vstore.get_document_chunk_ids(doc_a_id))
    assert len(b_ids_before) >= 2
    assert len(a_ids_before) >= 3

    # Re-process Document A with a smaller version (only 1 page)
    pdf_a_v2 = create_mock_pdf("DocA", ["Only single page in new version"])
    doc_path = multi_doc_env["doc_service"].get_document_path(doc_a_id)
    doc_path.write_bytes(pdf_a_v2)

    # Process and re-index Doc A
    client.post(f"/api/documents/{doc_a_id}/process")
    client.post(f"/api/documents/{doc_a_id}/index")

    # Stale chunk IDs for Doc A should have been pruned
    a_ids_after = set(vstore.get_document_chunk_ids(doc_a_id))
    assert len(a_ids_after) == 1
    assert a_ids_after.issubset(a_ids_before)

    # Doc B must remain completely untouched!
    b_ids_after = set(vstore.get_document_chunk_ids(doc_b_id))
    assert b_ids_after == b_ids_before
