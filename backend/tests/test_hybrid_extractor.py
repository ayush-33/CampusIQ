"""Unit and integration tests for HybridPDFExtractor (with mocked Gemini client)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from google.genai import errors
import pymupdf
import pytest

from app.core.config import Settings
from app.rag.extractor import EncryptedPDFError, InvalidPDFError
from app.rag.hybrid_extractor import (
    HybridExtractedPage,
    HybridExtractionError,
    HybridExtractionResult,
    HybridPDFExtractor,
    _render_page_image,
)
from app.rag.page_analyzer import PageClassification
from app.rag.splitter import PageAwareChunker
from app.schemas.chunk import ExtractedPage
from app.services.gemini_ocr_service import GeminiOCRService


def _make_rgb_pixmap(width: int = 240, height: int = 320, gray: int = 195) -> pymupdf.Pixmap:
    """Create synthetic raster image pixels in memory."""
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), 0)
    pix.clear_with(gray)
    return pix


def _make_settings(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ocr_enabled: bool = True,
    dpi: int = 150,
    max_retries: int = 2,
) -> Settings:
    """Create isolated Settings for hybrid extractor testing."""
    monkeypatch.setenv("GEMINI_OCR_ENABLED", "true" if ocr_enabled else "false")
    monkeypatch.setenv("GEMINI_API_KEY", "test-hybrid-secret")
    monkeypatch.setenv("GEMINI_OCR_MODEL_NAME", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_OCR_DPI", str(dpi))
    monkeypatch.setenv("GEMINI_OCR_MAX_RETRIES", str(max_retries))
    monkeypatch.setenv("GEMINI_OCR_TIMEOUT_SECONDS", "30.0")
    monkeypatch.setenv("GEMINI_OCR_TOTAL_TIMEOUT_SECONDS", "90.0")
    return Settings()


def _make_extractor(
    cfg: Settings,
    side_effect=None,
    responses: list[str] | None = None,
) -> tuple[HybridPDFExtractor, MagicMock]:
    """Instantiate HybridPDFExtractor wired with a mocked Gemini client and zero-delay sleeper."""
    mock_client = MagicMock()
    if side_effect is not None:
        mock_client.models.generate_content.side_effect = side_effect
    elif responses is not None:
        mock_client.models.generate_content.side_effect = [
            SimpleNamespace(text=txt) for txt in responses
        ]
    else:
        mock_client.models.generate_content.return_value = SimpleNamespace(text="Mock OCR text")

    ocr_service = GeminiOCRService(
        gemini_client=mock_client,
        app_settings=cfg,
        sleep_fn=lambda _: None,
    )
    extractor = HybridPDFExtractor(ocr_service=ocr_service, app_settings=cfg)
    return extractor, mock_client


def test_digital_only_pdf_uses_pymupdf_with_zero_gemini_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Digital PDFs (including tiny decorative logos) never trigger rendering or Gemini OCR."""
    cfg = _make_settings(monkeypatch, ocr_enabled=True)
    extractor, mock_client = _make_extractor(cfg)

    pdf_path = tmp_path / "digital_only.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 72), "Database Indexing: B+ Trees and Hash Indexes in PostgreSQL. " * 3)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 72), "Concurrency Control: MVCC and Two-Phase Locking Protocols. " * 3)
    p2.insert_image(pymupdf.Rect(520, 20, 545, 45), pixmap=_make_rgb_pixmap(25, 25, 100))
    doc.save(str(pdf_path))
    doc.close()

    result = extractor.extract_pages(pdf_path)

    assert isinstance(result, HybridExtractionResult)
    assert result.success is True
    assert result.total_pages == 2
    assert result.document_extraction_method == "pymupdf"
    assert result.document_ocr_status == "not_required"
    assert result.failed_ocr_pages == []
    assert [p.page_number for p in result.pages] == [1, 2]
    assert all(p.classification == PageClassification.DIGITAL_TEXT for p in result.pages)
    assert all(p.ocr_status == "not_required" for p in result.pages)
    mock_client.models.generate_content.assert_not_called()


def test_scanned_image_only_pdf_triggers_gemini_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Image-only scanned PDFs render OCR pages and transcribe via Gemini."""
    cfg = _make_settings(monkeypatch, ocr_enabled=True, dpi=150)
    extractor, mock_client = _make_extractor(
        cfg,
        responses=["Scanned Page 1: Virtual Memory Paging", "Scanned Page 2: TLB Hit Rate"],
    )

    pdf_path = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    for _ in range(2):
        page = doc.new_page(width=595, height=842)
        page.insert_image(pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 210))
    doc.save(str(pdf_path))
    doc.close()

    result = extractor.extract_pages(pdf_path)

    assert result.success is True
    assert result.total_pages == 2
    assert result.document_extraction_method == "gemini_ocr"
    assert result.document_ocr_status == "completed"
    assert mock_client.models.generate_content.call_count == 2
    assert result.pages[0].text == "Scanned Page 1: Virtual Memory Paging"
    assert result.pages[1].text == "Scanned Page 2: TLB Hit Rate"
    assert result.pages[0].metadata["render_dpi"] == 150
    assert result.pages[0].metadata["render_mime_type"] == "image/png"


def test_handwritten_image_page_and_retry_count_tracked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Handwritten pages transcribe cleanly and propagate Gemini OCR retry counts."""
    cfg = _make_settings(monkeypatch, ocr_enabled=True, max_retries=2)
    transient_503 = errors.APIError(
        503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Temporary busy"}}
    )
    extractor, mock_client = _make_extractor(
        cfg,
        side_effect=[
            transient_503,
            SimpleNamespace(text="Handwritten proof: Let T(n) = 2T(n/2) + O(n)"),
        ],
    )

    pdf_path = tmp_path / "handwritten.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # Vector ink + handwritten scan
    page.draw_line((60, 120), (300, 125), color=(0, 0, 0), width=1.5)
    page.insert_image(pymupdf.Rect(30, 140, 550, 780), pixmap=_make_rgb_pixmap(280, 360, 185))
    doc.save(str(pdf_path))
    doc.close()

    result = extractor.extract_pages(pdf_path)

    assert result.success is True
    assert result.total_ocr_retries == 1
    assert result.pages[0].ocr_retry_count == 1
    assert result.pages[0].ocr_status == "completed"
    assert "T(n) = 2T(n/2)" in result.pages[0].text
    assert mock_client.models.generate_content.call_count == 2


def test_mixed_content_page_retains_digital_and_deduplicates_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mixed pages retain PyMuPDF text first, deduplicate repeated lines, and keep novel visual text."""
    cfg = _make_settings(monkeypatch, ocr_enabled=True)
    digital_line_1 = "Lecture 6: Dynamic Programming Foundations and Optimal Substructure."
    digital_line_2 = "Definition: Overlapping subproblems allow memoized polynomial solutions."
    ocr_response = (
        f"{digital_line_1}\n"
        f"{digital_line_2}\n"
        "Handwritten Diagram Annotation: dp[i] = max(dp[i-1], dp[i-2] + val[i])\n"
        "Figure Note: Base cases dp[0] = 0, dp[1] = val[1]"
    )
    extractor, mock_client = _make_extractor(cfg, responses=[ocr_response])

    pdf_path = tmp_path / "mixed.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 72), f"{digital_line_1}\n{digital_line_2}")
    page.insert_image(pymupdf.Rect(80, 180, 500, 620), pixmap=_make_rgb_pixmap(300, 340, 175))
    doc.save(str(pdf_path))
    doc.close()

    result = extractor.extract_pages(pdf_path)

    assert result.success is True
    assert result.document_extraction_method == "hybrid"
    page_res = result.pages[0]
    assert page_res.classification == PageClassification.MIXED_CONTENT
    assert page_res.extraction_method == "hybrid"
    assert page_res.ocr_status == "completed"
    # Digital lines appear once (not duplicated by full-page OCR output)
    assert page_res.text.count(digital_line_1) == 1
    assert page_res.text.count(digital_line_2) == 1
    # Handwritten/diagram visual annotations are preserved
    assert "dp[i] = max(dp[i-1], dp[i-2] + val[i])" in page_res.text
    assert "Base cases dp[0] = 0" in page_res.text
    assert page_res.metadata["mixed_merge"]["deduplicated_lines"] == 2
    mock_client.models.generate_content.assert_called_once()


def test_truly_blank_pages_skipped_without_gemini_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Truly blank PDF produces BLANK skipped pages with zero characters and no Gemini calls."""
    cfg = _make_settings(monkeypatch, ocr_enabled=True)
    extractor, mock_client = _make_extractor(cfg)

    pdf_path = tmp_path / "blank_only.pdf"
    doc = pymupdf.open()
    doc.new_page(width=595, height=842)
    doc.new_page(width=595, height=842)
    doc.save(str(pdf_path))
    doc.close()

    result = extractor.extract_pages(pdf_path)

    assert result.total_pages == 2
    assert result.total_characters == 0
    assert result.success is False
    assert result.document_extraction_method == "skip"
    assert result.document_ocr_status == "skipped"
    assert all(p.classification == PageClassification.BLANK for p in result.pages)
    assert all(p.ocr_status == "skipped" and p.text == "" for p in result.pages)
    mock_client.models.generate_content.assert_not_called()


def test_heterogeneous_multipage_pdf_preserves_order_and_chunker_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Heterogeneous PDF maintains 1-based page order and feeds directly into PageAwareChunker."""
    cfg = _make_settings(monkeypatch, ocr_enabled=True)
    extractor, mock_client = _make_extractor(
        cfg,
        responses=[
            "Page 3 OCR content: Red-Black Tree Rotation Invariants",
            "Page 4 digital commentary already extracted.\nHandwritten sketch: Left-Rotate(x)",
            "Page 5 vector notes: Time Complexity = O(log N)",
        ],
    )

    pdf_path = tmp_path / "heterogeneous.pdf"
    doc = pymupdf.open()

    # Page 1: Digital
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 60), "Page 1 Digital Notes: Balanced Search Trees Introduction and Motivation. " * 2)
    # Page 2: Blank
    doc.new_page(width=595, height=842)
    # Page 3: Scanned image
    p3 = doc.new_page(width=595, height=842)
    p3.insert_image(pymupdf.Rect(25, 25, 570, 815), pixmap=_make_rgb_pixmap(320, 420, 200))
    # Page 4: Mixed
    p4 = doc.new_page(width=595, height=842)
    p4.insert_text((50, 60), "Page 4 digital commentary already extracted. Plus detailed algorithmic proofs. " * 2)
    p4.insert_image(pymupdf.Rect(80, 180, 500, 620), pixmap=_make_rgb_pixmap(280, 320, 180))
    # Page 5: Vector drawings
    p5 = doc.new_page(width=595, height=842)
    p5.draw_line((60, 100), (400, 100), color=(0, 0, 0), width=1.8)

    doc.save(str(pdf_path))
    doc.close()

    result = extractor.extract_pages(pdf_path)

    assert result.success is True
    assert result.total_pages == 5
    assert result.document_extraction_method == "hybrid"
    assert result.document_ocr_status == "completed"
    assert [p.page_number for p in result.pages] == [1, 2, 3, 4, 5]
    assert [p.extraction_method for p in result.pages] == [
        "pymupdf",
        "skip",
        "gemini_ocr",
        "hybrid",
        "gemini_ocr",
    ]
    # Gemini called only for pages 3, 4, and 5 (never for page 1 digital or page 2 blank)
    assert mock_client.models.generate_content.call_count == 3

    # Verify direct compatibility with PageAwareChunker
    assert all(isinstance(p, ExtractedPage) for p in result.pages)
    chunker = PageAwareChunker(chunk_size=500, chunk_overlap=50)
    chunks = chunker.chunk_pages(result.pages, document_id="doc_hybrid_1", document_name="notes.pdf")

    chunk_pages = [c.page_number for c in chunks]
    assert 2 not in chunk_pages  # Blank page skipped
    assert set(chunk_pages) == {1, 3, 4, 5}
    assert any("Red-Black Tree Rotation Invariants" in c.text for c in chunks if c.page_number == 3)
    assert any("Left-Rotate(x)" in c.text for c in chunks if c.page_number == 4)
    assert any("O(log N)" in c.text for c in chunks if c.page_number == 5)

    # Verify plain ExtractedPage conversion and metadata dictionary
    plain_pages = result.to_extracted_pages()
    assert len(plain_pages) == 5
    assert all(type(p) is ExtractedPage for p in plain_pages)

    meta = result.to_document_metadata()
    assert meta["total_pages"] == 5
    assert meta["document_ocr_status"] == "completed"
    assert set(meta["pages"].keys()) == {"1", "2", "3", "4", "5"}


def test_gemini_ocr_failure_preserves_other_pages_and_marks_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OCR failure on one page records error telemetry without losing other pages or marking success."""
    cfg = _make_settings(monkeypatch, ocr_enabled=True, max_retries=0)
    err_503 = errors.APIError(
        503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Model overloaded"}}
    )
    extractor, _ = _make_extractor(
        cfg,
        side_effect=[err_503, SimpleNamespace(text="Page 3 OCR succeeded cleanly")],
    )

    pdf_path = tmp_path / "partial_failure.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 72), "Page 1 Digital Text Remains Accessible Despite Page 2 Error. " * 2)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_image(pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 190))
    p3 = doc.new_page(width=595, height=842)
    p3.insert_image(pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 200))
    doc.save(str(pdf_path))
    doc.close()

    result = extractor.extract_pages(pdf_path)

    assert result.success is False
    assert result.document_ocr_status == "partial"
    assert result.failed_ocr_pages == [2]
    assert [p.page_number for p in result.pages] == [1, 2, 3]
    assert result.pages[0].ocr_status == "not_required"
    assert "Page 1 Digital Text" in result.pages[0].text
    assert result.pages[1].ocr_status == "failed"
    assert result.pages[1].error_code == "ocr_service_unavailable"
    assert result.pages[1].text == ""
    assert result.pages[2].ocr_status == "completed"
    assert result.pages[2].text == "Page 3 OCR succeeded cleanly"

    # Verify strict=True raises HybridExtractionError carrying partial result
    strict_extractor, _ = _make_extractor(
        cfg,
        side_effect=[err_503, SimpleNamespace(text="Page 3 OCR succeeded cleanly")],
    )
    with pytest.raises(HybridExtractionError) as exc_info:
        strict_extractor.extract_pages(pdf_path, strict=True)
    assert exc_info.value.result is not None
    assert exc_info.value.result.failed_ocr_pages == [2]


def test_pdf_rendering_failure_handled_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Page rendering failures mark that page failed without crashing or corrupting sibling pages."""
    cfg = _make_settings(monkeypatch, ocr_enabled=True)
    extractor, mock_client = _make_extractor(cfg)

    pdf_path = tmp_path / "render_fail.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 72), "Page 1 Digital Section That Must Still Be Preserved Cleanly. " * 2)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_image(pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 200))
    doc.save(str(pdf_path))
    doc.close()

    with patch(
        "app.rag.hybrid_extractor._render_page_image",
        side_effect=RuntimeError("Simulated pixmap allocation error"),
    ):
        result = extractor.extract_pages(pdf_path)

    assert result.success is False
    assert result.document_ocr_status == "partial"
    assert result.failed_ocr_pages == [2]
    assert "Page 1 Digital Section" in result.pages[0].text
    assert result.pages[1].ocr_status == "failed"
    assert result.pages[1].error_code == "page_render_error"
    mock_client.models.generate_content.assert_not_called()


def test_render_size_limit_falls_back_to_jpeg(tmp_path: Path) -> None:
    """When PNG exceeds max_bytes, _render_page_image falls back safely to JPEG."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 72), "Sample page content " * 40)

    class _FakePix:
        def tobytes(self, fmt: str) -> bytes:
            if fmt == "png":
                return b"P" * 5000
            return b"J" * 1200

    with patch.object(pymupdf.Page, "get_pixmap", return_value=_FakePix()):
        img_bytes, mime, used_dpi = _render_page_image(page, dpi=200, max_bytes=2000)

    doc.close()
    assert mime == "image/jpeg"
    assert len(img_bytes) == 1200
    assert used_dpi == 200


def test_ocr_disabled_behavior_handles_digital_and_scanned_distinctly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With OCR disabled: digital PDFs succeed, scanned PDFs mark disabled without calling Gemini."""
    cfg = _make_settings(monkeypatch, ocr_enabled=False)
    extractor, mock_client = _make_extractor(cfg)

    scanned_pdf = tmp_path / "scanned_disabled.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(20, 20, 575, 822), pixmap=_make_rgb_pixmap(300, 400, 200))
    doc.save(str(scanned_pdf))
    doc.close()

    res = extractor.extract_pages(scanned_pdf)
    assert res.success is False
    assert res.document_ocr_status == "disabled"
    assert res.failed_ocr_pages == [1]
    assert res.pages[0].ocr_status == "disabled"
    assert res.pages[0].error_code == "ocr_disabled"
    mock_client.models.generate_content.assert_not_called()


def test_invalid_missing_and_encrypted_pdfs_raise_expected_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing, corrupt, and encrypted PDFs reuse standard FileNotFoundError/InvalidPDFError/EncryptedPDFError."""
    cfg = _make_settings(monkeypatch, ocr_enabled=True)
    extractor, mock_client = _make_extractor(cfg)

    with pytest.raises(FileNotFoundError):
        extractor.extract_pages(tmp_path / "missing.pdf")

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"corrupted non-pdf bytes")
    with pytest.raises(InvalidPDFError):
        extractor.extract_pages(corrupt_pdf)

    encrypted_pdf = tmp_path / "encrypted.pdf"
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((50, 50), "Encrypted academic content")
    doc.save(
        str(encrypted_pdf),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="pw",
        owner_pw="pw",
    )
    doc.close()
    with pytest.raises(EncryptedPDFError):
        extractor.extract_pages(encrypted_pdf)

    mock_client.models.generate_content.assert_not_called()
