"""Integration tests for Hybrid OCR pipeline across DocumentProcessingService, API, Indexing, and DB."""

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from google.genai import errors
import pymupdf
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.core.config import Settings
from app.db.database import Base, get_db
from app.main import app
from app.models.document import DocumentModel
from app.rag.embeddings import FakeEmbeddingService, get_embedding_service
from app.rag.hybrid_extractor import HybridPDFExtractor
from app.rag.vectorstore import VectorStoreService, get_vector_store_service
from app.services.conversation_service import ConversationService, DocumentNotIndexedError
from app.services.retrieval_service import RetrievalService, get_retrieval_service
from app.services.document_indexing_service import (
    DocumentIndexingService,
    get_document_indexing_service,
)
from app.services.document_processing_service import (
    DocumentProcessingService,
    get_document_processing_service,
)
from app.services.document_service import DocumentService, get_document_service
from app.services.gemini_ocr_service import GeminiOCRService

client = TestClient(app)


def _make_rgb_pixmap(width: int = 260, height: int = 340, gray: int = 195) -> pymupdf.Pixmap:
    """Create a synthetic raster image in memory."""
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), 0)
    pix.clear_with(gray)
    return pix


def _make_pdf_from_builder(builder_fn) -> bytes:
    """Construct PDF bytes safely via PyMuPDF."""
    doc = pymupdf.open()
    builder_fn(doc)
    raw = doc.tobytes()
    doc.close()
    return raw


def _build_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    ocr_enabled: bool = True,
    max_retries: int = 1,
    api_key: str = "test-pipeline-secret-key",
    side_effect=None,
    responses: list[str] | None = None,
):
    """Build isolated storage, SQLite DB, ChromaDB, fake embeddings, and mocked OCR stack."""
    monkeypatch.setenv("GEMINI_OCR_ENABLED", "true" if ocr_enabled else "false")
    monkeypatch.setenv("GEMINI_API_KEY", api_key)
    monkeypatch.setenv("GEMINI_OCR_MODEL_NAME", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_OCR_MAX_RETRIES", str(max_retries))
    monkeypatch.setenv("GEMINI_OCR_DPI", "150")
    monkeypatch.setenv("GEMINI_OCR_TIMEOUT_SECONDS", "30.0")
    monkeypatch.setenv("GEMINI_OCR_TOTAL_TIMEOUT_SECONDS", "90.0")
    cfg = Settings()

    mock_client = MagicMock()
    if side_effect is not None:
        mock_client.models.generate_content.side_effect = side_effect
    elif responses is not None:
        mock_client.models.generate_content.side_effect = [
            SimpleNamespace(text=txt) for txt in responses
        ]
    else:
        mock_client.models.generate_content.return_value = SimpleNamespace(text="Default OCR output")

    ocr_service = GeminiOCRService(
        gemini_client=mock_client,
        app_settings=cfg,
        sleep_fn=lambda _: None,
    )
    hybrid_extractor = HybridPDFExtractor(ocr_service=ocr_service, app_settings=cfg)

    upload_dir = tmp_path / "uploads"
    metadata_file = tmp_path / "data" / "documents.json"
    chunks_dir = tmp_path / "data" / "chunks"
    chroma_dir = tmp_path / "data" / "chroma"

    vector_store = VectorStoreService(
        persist_dir=chroma_dir,
        collection_name="test_hybrid_pipeline",
        dimension=384,
    )
    fake_embeddings = FakeEmbeddingService(dimension=384)
    doc_service = DocumentService(
        upload_dir=upload_dir,
        metadata_file=metadata_file,
        chunks_dir=chunks_dir,
        vector_store_service=vector_store,
    )
    processing_service = DocumentProcessingService(
        document_service=doc_service,
        chunks_dir=chunks_dir,
        hybrid_extractor=hybrid_extractor,
    )
    indexing_service = DocumentIndexingService(
        document_service=doc_service,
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

    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_document_processing_service] = lambda: processing_service
    app.dependency_overrides[get_embedding_service] = lambda: fake_embeddings
    app.dependency_overrides[get_vector_store_service] = lambda: vector_store
    app.dependency_overrides[get_document_indexing_service] = lambda: indexing_service
    retrieval_service = RetrievalService(
        embedding_service=fake_embeddings,
        vector_store_service=vector_store,
        document_service=doc_service,
    )
    app.dependency_overrides[get_retrieval_service] = lambda: retrieval_service
    app.dependency_overrides[get_db] = lambda: db_session

    return {
        "cfg": cfg,
        "mock_client": mock_client,
        "doc_service": doc_service,
        "processing_service": processing_service,
        "indexing_service": indexing_service,
        "retrieval_service": retrieval_service,
        "vector_store": vector_store,
        "chunks_dir": chunks_dir,
        "db": db_session,
        "engine": engine,
    }


def _teardown_env(env) -> None:
    app.dependency_overrides.clear()
    env["db"].close()
    Base.metadata.drop_all(env["engine"])
    env["engine"].dispose()


def _make_api_error(code: int, status_text: str, message: str) -> errors.APIError:
    return errors.APIError(
        code,
        {"error": {"code": code, "status": status_text, "message": message}},
    )


def test_digital_pdf_regression_uses_pymupdf_no_gemini_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Digital PDFs process, persist DB metadata, and index deterministically without Gemini calls."""
    env = _build_env(tmp_path, monkeypatch, ocr_enabled=True)
    try:
        pdf_bytes = _make_pdf_from_builder(
            lambda d: [
                d.new_page().insert_text((50, 72), "Page 1: Distributed Consensus and Raft Protocol. " * 2),
                d.new_page().insert_text((50, 72), "Page 2: Snapshot Isolation and Serializable MVCC. " * 2),
            ]
        )

        up = client.post("/api/documents/upload", files={"file": ("raft.pdf", BytesIO(pdf_bytes), "application/pdf")})
        assert up.status_code == 201
        doc_id = up.json()["document"]["id"]

        proc = client.post(f"/api/documents/{doc_id}/process")
        assert proc.status_code == 200
        proc_data = proc.json()
        assert proc_data["extraction_method"] == "pymupdf"
        assert proc_data["ocr_status"] == "not_required"
        assert proc_data["ocr_retry_count"] == 0
        assert proc_data["total_pages"] == 2
        assert proc_data["processed_at"] is not None

        env["mock_client"].models.generate_content.assert_not_called()

        idx = client.post(f"/api/documents/{doc_id}/index")
        assert idx.status_code == 200
        chunk_ids = set(env["vector_store"].get_document_chunk_ids(doc_id))
        assert f"{doc_id}_p1_c0" in chunk_ids
        assert f"{doc_id}_p2_c1" in chunk_ids

        db_doc = env["db"].get(DocumentModel, doc_id)
        assert db_doc is not None
        assert db_doc.processing_status == "completed"
        assert db_doc.indexing_status == "completed"
        assert db_doc.ocr_status == "not_required"
        assert db_doc.extraction_method == "pymupdf"
        assert db_doc.processed_at is not None
    finally:
        _teardown_env(env)


def test_scanned_and_handwritten_pdf_ocr_end_to_end_with_retry_and_vector_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scanned + handwritten PDF transcribes via Gemini OCR, retries transients, persists DB/API metadata, and indexes."""
    err_503 = _make_api_error(503, "UNAVAILABLE", "Temporary overload")
    env = _build_env(
        tmp_path,
        monkeypatch,
        ocr_enabled=True,
        max_retries=2,
        side_effect=[
            err_503,
            SimpleNamespace(text="Page 1 Scanned Title: Eigenvalues and Spectral Decomposition."),
            SimpleNamespace(text="Page 2 Handwritten Proof: A^T = A implies real eigenvalues."),
        ],
    )
    try:
        def build_scanned_and_handwritten(doc):
            p1 = doc.new_page(width=595, height=842)
            p1.insert_image(pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 200))
            p2 = doc.new_page(width=595, height=842)
            p2.draw_line((60, 120), (300, 125), color=(0, 0, 0), width=1.5)
            p2.insert_image(pymupdf.Rect(30, 140, 560, 800), pixmap=_make_rgb_pixmap(300, 400, 185))

        pdf_bytes = _make_pdf_from_builder(build_scanned_and_handwritten)
        up = client.post("/api/documents/upload", files={"file": ("linear_algebra_notes.pdf", BytesIO(pdf_bytes), "application/pdf")})
        assert up.status_code == 201
        doc_id = up.json()["document"]["id"]

        proc = client.post(f"/api/documents/{doc_id}/process")
        assert proc.status_code == 200
        proc_data = proc.json()
        assert proc_data["extraction_method"] == "gemini_ocr"
        assert proc_data["ocr_status"] == "completed"
        assert proc_data["ocr_retry_count"] == 1
        assert proc_data["total_pages"] == 2
        assert proc_data["total_chunks"] == 2

        idx = client.post(f"/api/documents/{doc_id}/index")
        assert idx.status_code == 200
        assert set(env["vector_store"].get_document_chunk_ids(doc_id)) == {
            f"{doc_id}_p1_c0",
            f"{doc_id}_p2_c1",
        }

        # Verify GET /api/documents exposes persisted OCR & processing metadata
        listed = client.get("/api/documents").json()
        assert listed["total"] == 1
        doc_meta = listed["documents"][0]
        assert doc_meta["processing_status"] == "completed"
        assert doc_meta["indexing_status"] == "completed"
        assert doc_meta["ocr_status"] == "completed"
        assert doc_meta["extraction_method"] == "gemini_ocr"
        assert doc_meta["ocr_retry_count"] == 1
        assert doc_meta["total_pages"] == 2
        assert doc_meta["total_chunks"] == 2

        # Verify PostgreSQL/SQLAlchemy DocumentModel provenance
        db_doc = env["db"].get(DocumentModel, doc_id)
        assert db_doc.page_extraction_metadata["document_ocr_status"] == "completed"
        assert db_doc.page_extraction_metadata["pages"]["1"]["ocr_retry_count"] == 1
    finally:
        _teardown_env(env)


def test_mixed_content_and_blank_pages_preserve_provenance_and_page_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mixed pages retain digital + novel OCR text while blank pages are skipped without shifting page numbers."""
    digital_intro = "Chapter 3: Dijkstra Shortest Path Algorithm and Priority Queues."
    env = _build_env(
        tmp_path,
        monkeypatch,
        ocr_enabled=True,
        responses=[f"{digital_intro}\nHandwritten margin formula: relax(u, v, w)"],
    )
    try:
        def build_mixed_with_blank(doc):
            doc.new_page(width=595, height=842)  # Page 1: Blank
            p2 = doc.new_page(width=595, height=842)  # Page 2: Mixed
            p2.insert_text((50, 72), digital_intro)
            p2.insert_image(pymupdf.Rect(80, 180, 500, 620), pixmap=_make_rgb_pixmap(300, 340, 180))

        pdf_bytes = _make_pdf_from_builder(build_mixed_with_blank)
        up = client.post("/api/documents/upload", files={"file": ("graphs_mixed.pdf", BytesIO(pdf_bytes), "application/pdf")})
        doc_id = up.json()["document"]["id"]

        proc = client.post(f"/api/documents/{doc_id}/process")
        assert proc.status_code == 200
        assert proc.json()["extraction_method"] == "hybrid"
        assert proc.json()["ocr_status"] == "completed"
        assert proc.json()["total_pages"] == 2

        chunks = env["processing_service"].get_chunks(doc_id)
        assert len(chunks) == 1
        assert chunks[0].page_number == 2
        assert chunks[0].chunk_id == f"{doc_id}_p2_c0"
        assert chunks[0].text.count(digital_intro) == 1
        assert "relax(u, v, w)" in chunks[0].text
    finally:
        _teardown_env(env)


def test_blank_pdf_preserves_422_and_skips_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Truly blank PDFs return HTTP 422 with 'no extractable text' and record ocr_status='skipped'."""
    env = _build_env(tmp_path, monkeypatch, ocr_enabled=True)
    try:
        pdf_bytes = _make_pdf_from_builder(lambda d: [d.new_page(), d.new_page()])
        doc_id = client.post("/api/documents/upload", files={"file": ("empty.pdf", BytesIO(pdf_bytes), "application/pdf")}).json()["document"]["id"]

        proc = client.post(f"/api/documents/{doc_id}/process")
        assert proc.status_code == 422
        assert "no extractable text" in proc.json()["detail"].lower()
        assert not (env["chunks_dir"] / f"{doc_id}.json").exists()

        db_doc = env["db"].get(DocumentModel, doc_id)
        assert db_doc.processing_status == "failed"
        assert db_doc.ocr_status == "skipped"
        assert db_doc.extraction_method == "skip"
    finally:
        _teardown_env(env)


def test_ocr_disabled_fails_closed_on_scanned_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With GEMINI_OCR_ENABLED=false, scanned PDFs return 422, record 'disabled', and cannot index."""
    env = _build_env(tmp_path, monkeypatch, ocr_enabled=False)
    try:
        pdf_bytes = _make_pdf_from_builder(
            lambda d: d.new_page(width=595, height=842).insert_image(
                pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 200)
            )
        )
        doc_id = client.post("/api/documents/upload", files={"file": ("scan_disabled.pdf", BytesIO(pdf_bytes), "application/pdf")}).json()["document"]["id"]

        proc = client.post(f"/api/documents/{doc_id}/process")
        assert proc.status_code == 422
        assert "disabled" in proc.json()["detail"].lower()
        env["mock_client"].models.generate_content.assert_not_called()
        assert not (env["chunks_dir"] / f"{doc_id}.json").exists()

        db_doc = env["db"].get(DocumentModel, doc_id)
        assert db_doc.processing_status == "failed"
        assert db_doc.ocr_status == "disabled"
        assert db_doc.processed_at is None

        idx = client.post(f"/api/documents/{doc_id}/index")
        assert idx.status_code == 400
    finally:
        _teardown_env(env)


@pytest.mark.parametrize(
    ("exc_factory", "expected_http", "expected_key"),
    [
        (lambda: _make_api_error(429, "RESOURCE_EXHAUSTED", "Quota exhausted"), 429, "rate limit"),
        (lambda: TimeoutError("timed out"), 504, "timed out"),
        (lambda: _make_api_error(401, "UNAUTHENTICATED", "API_KEY_INVALID SUPER_SECRET_XYZ"), 503, "authentication"),
    ],
)
def test_ocr_rate_limit_timeout_and_auth_errors_persist_diagnostics_and_sanitize_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_factory,
    expected_http: int,
    expected_key: str,
) -> None:
    """Rate-limit (429), timeout (504), and auth/config (503) errors persist metadata without leaking secrets."""
    env = _build_env(
        tmp_path,
        monkeypatch,
        ocr_enabled=True,
        max_retries=1,
        api_key="SUPER_SECRET_XYZ",
        side_effect=[exc_factory(), exc_factory()],
    )
    try:
        pdf_bytes = _make_pdf_from_builder(
            lambda d: d.new_page(width=595, height=842).insert_image(
                pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 200)
            )
        )
        doc_id = client.post("/api/documents/upload", files={"file": ("scan_err.pdf", BytesIO(pdf_bytes), "application/pdf")}).json()["document"]["id"]

        proc = client.post(f"/api/documents/{doc_id}/process")
        assert proc.status_code == expected_http
        detail = proc.json()["detail"]
        assert expected_key in detail.lower()
        assert "SUPER_SECRET_XYZ" not in detail

        db_doc = env["db"].get(DocumentModel, doc_id)
        assert db_doc.processing_status == "failed"
        assert db_doc.ocr_status == "failed"
        assert db_doc.ocr_error_message is not None
        assert "SUPER_SECRET_XYZ" not in db_doc.ocr_error_message
        assert not (env["chunks_dir"] / f"{doc_id}.json").exists()
    finally:
        _teardown_env(env)


def test_partial_ocr_and_render_failures_fail_closed_and_block_indexing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partial failures (page 1 digital OK, page 2 OCR or render failure) must NOT write chunks or allow indexing."""
    err_503 = _make_api_error(503, "UNAVAILABLE", "Model unavailable")
    env = _build_env(
        tmp_path,
        monkeypatch,
        ocr_enabled=True,
        max_retries=0,
        side_effect=err_503,
    )
    try:
        def build_two_page_partial(doc):
            p1 = doc.new_page(width=595, height=842)
            p1.insert_text((50, 72), "Page 1 Digital Introduction that succeeded cleanly via PyMuPDF. " * 2)
            p2 = doc.new_page(width=595, height=842)
            p2.insert_image(pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 200))

        pdf_bytes = _make_pdf_from_builder(build_two_page_partial)
        doc_id = client.post("/api/documents/upload", files={"file": ("partial.pdf", BytesIO(pdf_bytes), "application/pdf")}).json()["document"]["id"]

        # 1. Partial OCR failure on page 2 -> 503, ocr_status='partial', no chunks, cannot index
        proc = client.post(f"/api/documents/{doc_id}/process")
        assert proc.status_code == 503
        assert "2" in proc.json()["detail"]
        assert not (env["chunks_dir"] / f"{doc_id}.json").exists()

        db_doc = env["db"].get(DocumentModel, doc_id)
        assert db_doc.processing_status == "failed"
        assert db_doc.ocr_status == "partial"
        assert db_doc.page_extraction_metadata["failed_ocr_pages"] == [2]

        assert client.post(f"/api/documents/{doc_id}/index").status_code == 400

        # 2. Duplicate SHA-256 upload must NOT reuse a failed/incomplete document
        dup_up = client.post("/api/documents/upload", files={"file": ("partial_copy.pdf", BytesIO(pdf_bytes), "application/pdf")})
        assert dup_up.status_code == 201
        dup_id = dup_up.json()["document"]["id"]
        assert dup_id != doc_id

        # 3. Rendering failure on page 2 -> 502, ocr_status='partial', no chunks
        with patch("app.rag.hybrid_extractor._render_page_image", side_effect=RuntimeError("Render boom")):
            proc_render = client.post(f"/api/documents/{dup_id}/process")
        assert proc_render.status_code == 502
        db_dup = env["db"].get(DocumentModel, dup_id)
        assert db_dup.processing_status == "failed"
        assert db_dup.ocr_status == "partial"
        assert db_dup.page_extraction_metadata["pages"]["2"]["error_code"] == "page_render_error"
    finally:
        _teardown_env(env)


def test_failed_retry_preserves_previous_chunks_and_successful_retry_replaces_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed retry keeps old valid chunks intact on disk (while blocking /index); successful retry replaces cleanly."""
    env = _build_env(
        tmp_path,
        monkeypatch,
        ocr_enabled=True,
        max_retries=0,
        side_effect=[
            SimpleNamespace(text="Version 1 OCR transcription: Initial notes."),
            _make_api_error(503, "UNAVAILABLE", "Temporary outage on retry"),
            SimpleNamespace(text="Version 2 OCR transcription: Updated and complete notes."),
        ],
    )
    try:
        pdf_bytes = _make_pdf_from_builder(
            lambda d: d.new_page(width=595, height=842).insert_image(
                pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 200)
            )
        )
        doc_id = client.post("/api/documents/upload", files={"file": ("retry_doc.pdf", BytesIO(pdf_bytes), "application/pdf")}).json()["document"]["id"]

        # 1. First run succeeds and indexes
        assert client.post(f"/api/documents/{doc_id}/process").status_code == 200
        chunk_file = env["chunks_dir"] / f"{doc_id}.json"
        original_chunk_bytes = chunk_file.read_bytes()
        assert b"Version 1" in original_chunk_bytes
        assert client.post(f"/api/documents/{doc_id}/index").status_code == 200

        # 2. Re-processing fails -> previous chunk JSON must NOT be destroyed/overwritten, yet /index blocks
        failed_retry = client.post(f"/api/documents/{doc_id}/process")
        assert failed_retry.status_code == 503
        assert chunk_file.read_bytes() == original_chunk_bytes
        assert client.post(f"/api/documents/{doc_id}/index").status_code == 400

        # 3. Subsequent retry succeeds -> chunks replaced cleanly, error cleared, /index succeeds with no duplicate vectors
        ok_retry = client.post(f"/api/documents/{doc_id}/process")
        assert ok_retry.status_code == 200
        assert ok_retry.json()["ocr_error_message"] is None
        updated_bytes = chunk_file.read_bytes()
        assert b"Version 2" in updated_bytes
        assert b"Version 1" not in updated_bytes

        db_doc = env["db"].get(DocumentModel, doc_id)
        assert db_doc.processing_status == "completed"
        assert db_doc.ocr_status == "completed"
        assert db_doc.ocr_error_message is None
        assert db_doc.processed_at is not None

        idx_retry = client.post(f"/api/documents/{doc_id}/index")
        assert idx_retry.status_code == 200
        assert idx_retry.json()["chunks_indexed"] == 1
        assert env["vector_store"].count() == 1
        assert env["vector_store"].get_document_chunk_ids(doc_id) == [f"{doc_id}_p1_c0"]

        # 4. Now duplicate upload cleanly reuses the completed + indexed document
        dup_res = client.post("/api/documents/upload", files={"file": ("retry_doc_copy.pdf", BytesIO(pdf_bytes), "application/pdf")})
        assert dup_res.status_code == 201
        assert dup_res.json()["document"]["id"] == doc_id
        assert dup_res.json()["document"]["ocr_status"] == "completed"
    finally:
        _teardown_env(env)


def test_reprocessing_resets_indexing_status_invalidates_stale_vectors_and_requires_reindex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reprocessing an indexed PDF resets indexing_status='pending', clears stale vectors, and blocks retrieval until re-indexed."""
    # Pass 1 (v1): 2 scanned pages -> 2 chunks/vectors
    # Pass 2 (v2 reprocessing): updated OCR shrinks content on page 2 to empty/skip -> 1 chunk/vector
    env = _build_env(
        tmp_path,
        monkeypatch,
        ocr_enabled=True,
        max_retries=0,
        side_effect=[
            SimpleNamespace(text="Version 1 Page 1: Quicksort divide and conquer pivot partition."),
            SimpleNamespace(text="Version 1 Page 2: Quicksort worst-case quadratic bound."),
            SimpleNamespace(text="Version 2 Page 1: Mergesort deterministic O(N log N) recurrence."),
            SimpleNamespace(text="Version 2 Page 2: Mergesort auxiliary space O(N)."),
        ],
    )
    try:
        # Build 2-page PDF: both scanned
        pdf_v1 = _make_pdf_from_builder(
            lambda d: [
                d.new_page(width=595, height=842).insert_image(
                    pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 200)
                ),
                d.new_page(width=595, height=842).insert_image(
                    pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 205)
                ),
            ]
        )

        # 1. Upload, process, and index v1
        doc_id = client.post(
            "/api/documents/upload",
            files={"file": ("sorting.pdf", BytesIO(pdf_v1), "application/pdf")},
        ).json()["document"]["id"]

        assert client.post(f"/api/documents/{doc_id}/process").status_code == 200
        assert client.post(f"/api/documents/{doc_id}/index").status_code == 200

        db_doc = env["db"].get(DocumentModel, doc_id)
        assert db_doc.indexing_status == "completed"
        assert set(env["vector_store"].get_document_chunk_ids(doc_id)) == {
            f"{doc_id}_p1_c0",
            f"{doc_id}_p2_c1",
        }

        # Pre-reprocess retrieval returns v1 chunks
        search_v1 = client.post(
            "/api/search",
            json={"query": "Quicksort pivot partition", "top_k": 5, "document_id": doc_id},
        )
        assert search_v1.status_code == 200
        assert search_v1.json()["results_count"] == 2
        assert any("Version 1 Page 1" in item["text"] for item in search_v1.json()["results"])

        # Swap stored PDF to 1-page PDF so v2 reprocessing yields strictly fewer chunks (1 vs 2)
        pdf_v2 = _make_pdf_from_builder(
            lambda d: d.new_page(width=595, height=842).insert_image(
                pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 195)
            )
        )
        stored_pdf = env["doc_service"].get_document_path(doc_id)
        stored_pdf.write_bytes(pdf_v2)

        # 2. Reprocess -> chunk file replaced cleanly; indexing_status MUST reset to 'pending'
        reproc = client.post(f"/api/documents/{doc_id}/process")
        assert reproc.status_code == 200
        assert reproc.json()["total_chunks"] == 1

        env["db"].refresh(db_doc)
        assert db_doc.processing_status == "completed"
        assert db_doc.indexing_status == "pending"

        # GET /api/documents exposes indexing_status='pending'
        listed = client.get("/api/documents").json()
        assert listed["documents"][0]["indexing_status"] == "pending"

        # Old v1 vectors were cleared so retrieval CANNOT return stale chunks before re-indexing
        assert env["vector_store"].get_document_chunk_ids(doc_id) == []
        search_before_reindex = client.post(
            "/api/search",
            json={"query": "Quicksort", "top_k": 5, "document_id": doc_id},
        )
        assert search_before_reindex.status_code == 200
        assert search_before_reindex.json()["results_count"] == 0

        # Conversation attachment is also blocked while indexing_status == 'pending'
        conv_svc = ConversationService()
        conv = conv_svc.create_conversation(env["db"])
        with pytest.raises(DocumentNotIndexedError):
            conv_svc.attach_document(env["db"], conv.id, doc_id)

        # 3. Re-index -> indexing_status restored to 'completed', only v2 deterministic vector exists, stale p2_c1 gone
        reidx = client.post(f"/api/documents/{doc_id}/index")
        assert reidx.status_code == 200
        assert reidx.json()["chunks_indexed"] == 1

        env["db"].refresh(db_doc)
        assert db_doc.indexing_status == "completed"
        assert env["vector_store"].get_document_chunk_ids(doc_id) == [f"{doc_id}_p1_c0"]
        assert env["vector_store"].count() == 1

        # Retrieval after re-indexing returns updated v2 text only (no old v1 content)
        search_after_reindex = client.post(
            "/api/search",
            json={"query": "Mergesort recurrence", "top_k": 5, "document_id": doc_id},
        )
        assert search_after_reindex.status_code == 200
        results_after = search_after_reindex.json()["results"]
        assert len(results_after) == 1
        assert "Version 2 Page 1: Mergesort" in results_after[0]["text"]
        assert "Version 1" not in results_after[0]["text"]
    finally:
        _teardown_env(env)


def test_failed_initial_processing_cannot_be_indexed_or_retrieved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document whose initial processing failed cannot be indexed or retrieved."""
    env = _build_env(
        tmp_path,
        monkeypatch,
        ocr_enabled=True,
        max_retries=0,
        side_effect=_make_api_error(503, "UNAVAILABLE", "OCR down"),
    )
    try:
        pdf_bytes = _make_pdf_from_builder(
            lambda d: d.new_page(width=595, height=842).insert_image(
                pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 200)
            )
        )
        doc_id = client.post(
            "/api/documents/upload",
            files={"file": ("failed_scan.pdf", BytesIO(pdf_bytes), "application/pdf")},
        ).json()["document"]["id"]

        assert client.post(f"/api/documents/{doc_id}/process").status_code == 503
        assert client.post(f"/api/documents/{doc_id}/index").status_code == 400

        search_res = client.post(
            "/api/search",
            json={"query": "anything", "top_k": 5, "document_id": doc_id},
        )
        assert search_res.status_code == 200
        assert search_res.json()["results_count"] == 0
        assert env["vector_store"].get_document_chunk_ids(doc_id) == []
    finally:
        _teardown_env(env)
