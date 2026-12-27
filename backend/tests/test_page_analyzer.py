"""Unit tests for PageAnalyzer page classification and inspection."""

from pathlib import Path
from unittest.mock import MagicMock
import pymupdf
import pytest

from app.core.config import Settings
from app.rag.extractor import EncryptedPDFError, InvalidPDFError
from app.rag.page_analyzer import (
    DocumentAnalysisSummary,
    ExtractionMethod,
    PageAnalysisResult,
    PageAnalyzer,
    PageClassification,
)


def _make_rgb_pixmap(width: int = 200, height: int = 200, gray: int = 180) -> pymupdf.Pixmap:
    """Create a synthetic raster pixmap in memory for embedding in test PDFs."""
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), 0)
    pix.clear_with(gray)
    return pix


def test_normal_digital_text_page(tmp_path: Path) -> None:
    """Normal digital text page classifies as DIGITAL_TEXT recommending PyMuPDF."""
    pdf_path = tmp_path / "digital.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (50, 72),
        "Lecture 1: Introduction to Distributed Systems and Fault Tolerance. " * 3,
    )
    doc.save(str(pdf_path))
    doc.close()

    analyzer = PageAnalyzer()
    results = analyzer.analyze_pages(pdf_path)

    assert len(results) == 1
    res = results[0]
    assert isinstance(res, PageAnalysisResult)
    assert res.page_number == 1
    assert res.char_count >= analyzer.min_digital_text_chars
    assert res.has_meaningful_text is True
    assert res.has_images is False
    assert res.image_count == 0
    assert res.has_drawings is False
    assert res.classification == PageClassification.DIGITAL_TEXT
    assert res.recommended_method == ExtractionMethod.PYMUPDF
    assert "digital" in res.reason.lower()


def test_digital_text_page_with_small_decorative_logo_stays_digital(tmp_path: Path) -> None:
    """Pages with rich digital text and only a tiny logo image are not flagged for OCR."""
    pdf_path = tmp_path / "digital_logo.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(
        (50, 100),
        "University Syllabus: Algorithms, Graph Theory, and Dynamic Programming. " * 4,
    )
    # Tiny 30x30 header badge (< 0.2% of A4 page area)
    logo = _make_rgb_pixmap(30, 30, 120)
    page.insert_image(pymupdf.Rect(500, 30, 530, 60), pixmap=logo)
    doc.save(str(pdf_path))
    doc.close()

    res = PageAnalyzer().analyze_pages(pdf_path)[0]
    assert res.has_images is True
    assert res.image_count == 1
    assert res.image_coverage_ratio < 0.05
    assert res.classification == PageClassification.DIGITAL_TEXT
    assert res.recommended_method == ExtractionMethod.PYMUPDF


def test_image_only_scanned_page_requires_ocr(tmp_path: Path) -> None:
    """Image-only scanned page without extractable text classifies as OCR_REQUIRED."""
    pdf_path = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    scan_img = _make_rgb_pixmap(400, 600, 210)
    page.insert_image(pymupdf.Rect(20, 20, 575, 822), pixmap=scan_img)
    doc.save(str(pdf_path))
    doc.close()

    res = PageAnalyzer().analyze_pages(pdf_path)[0]
    assert res.char_count == 0
    assert res.has_meaningful_text is False
    assert res.has_images is True
    assert res.image_count == 1
    assert res.image_coverage_ratio > 0.80
    assert res.classification == PageClassification.OCR_REQUIRED
    assert res.recommended_method == ExtractionMethod.GEMINI_OCR


def test_handwritten_image_with_minor_header_or_garbled_text_requires_ocr(tmp_path: Path) -> None:
    """Handwritten/scanned page with tiny stray header text or garbled encoding requires OCR."""
    pdf_path = tmp_path / "handwritten_with_header.pdf"
    doc = pymupdf.open()

    # Page 1: Scanned handwriting image + tiny page number/header below threshold
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((500, 30), "Page 1")
    p1.insert_image(pymupdf.Rect(30, 60, 565, 800), pixmap=_make_rgb_pixmap(300, 400, 190))

    # Page 2: Scanned image + >50 chars of non-meaningful punctuation/symbol noise
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 50), "--- ___ ... " * 8)
    p2.insert_image(pymupdf.Rect(30, 60, 565, 800), pixmap=_make_rgb_pixmap(300, 400, 190))
    doc.save(str(pdf_path))
    doc.close()

    results = PageAnalyzer().analyze_pages(pdf_path)
    assert results[0].classification == PageClassification.OCR_REQUIRED
    assert results[0].recommended_method == ExtractionMethod.GEMINI_OCR

    assert results[1].has_meaningful_text is False
    assert results[1].char_count >= 50
    assert results[1].classification == PageClassification.OCR_REQUIRED
    assert results[1].recommended_method == ExtractionMethod.GEMINI_OCR

    # Also verify corrupted Unicode replacement-character text layer without images triggers OCR_REQUIRED
    mock_page = MagicMock(spec=pymupdf.Page)
    mock_page.get_text.return_value = "\ufffd" * 80
    mock_page.get_images.return_value = []
    mock_page.get_image_info.return_value = []
    mock_page.get_drawings.return_value = []
    mock_page.rect = pymupdf.Rect(0, 0, 595, 842)

    garbled_res = PageAnalyzer().analyze_page(mock_page, page_number=1)
    assert garbled_res.has_meaningful_text is False
    assert garbled_res.classification == PageClassification.OCR_REQUIRED
    assert garbled_res.recommended_method == ExtractionMethod.GEMINI_OCR


def test_mixed_content_page_with_digital_text_and_large_image(tmp_path: Path) -> None:
    """Page containing substantial digital text plus a large diagram/note image uses HYBRID."""
    pdf_path = tmp_path / "mixed.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(
        (50, 72),
        "Section 4.2: Neural Network Backpropagation Derivation and Gradient Flow. " * 3,
    )
    # Substantial embedded diagram (~24% of page area)
    diagram = _make_rgb_pixmap(300, 400, 150)
    page.insert_image(pymupdf.Rect(100, 200, 400, 600), pixmap=diagram)
    doc.save(str(pdf_path))
    doc.close()

    res = PageAnalyzer().analyze_pages(pdf_path)[0]
    assert res.has_meaningful_text is True
    assert res.char_count >= 50
    assert res.has_images is True
    assert res.image_coverage_ratio >= 0.05
    assert res.classification == PageClassification.MIXED_CONTENT
    assert res.recommended_method == ExtractionMethod.HYBRID


def test_vector_drawings_page_not_classified_as_blank(tmp_path: Path) -> None:
    """Pages with vector strokes/drawings and no digital text must require OCR, not be BLANK."""
    pdf_path = tmp_path / "vector_handwriting.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # Simulate vector ink strokes (e.g., GoodNotes / stylus PDF)
    for offset in range(10):
        y = 100 + offset * 20
        page.draw_line((60, y), (320, y + 10), color=(0, 0, 0), width=1.5)
    page.draw_rect(pymupdf.Rect(60, 350, 260, 500), color=(0, 0, 1), width=1.2)
    doc.save(str(pdf_path))
    doc.close()

    res = PageAnalyzer().analyze_pages(pdf_path)[0]
    assert res.char_count == 0
    assert res.has_drawings is True
    assert res.drawing_count >= 11
    assert res.classification == PageClassification.OCR_REQUIRED
    assert res.recommended_method == ExtractionMethod.GEMINI_OCR


def test_truly_blank_pages_classified_as_blank(tmp_path: Path) -> None:
    """Truly empty or whitespace/punctuation-only pages with no visuals classify as BLANK."""
    pdf_path = tmp_path / "blank_pages.pdf"
    doc = pymupdf.open()
    # Page 1: completely empty
    doc.new_page(width=595, height=842)
    # Page 2: whitespace only + full-page solid white background fill
    p2 = doc.new_page(width=595, height=842)
    p2.draw_rect(pymupdf.Rect(0, 0, 595, 842), color=None, fill=(1, 1, 1))
    p2.insert_text((50, 50), "    \n\t   ")
    # Page 3: pure decorative punctuation dashes only (no alphanumeric characters)
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((50, 50), "--- ___ ...")
    doc.save(str(pdf_path))
    doc.close()

    results = PageAnalyzer().analyze_pages(pdf_path)
    assert len(results) == 3
    for res in results:
        assert res.classification == PageClassification.BLANK
        assert res.recommended_method == ExtractionMethod.SKIP
        assert res.has_images is False
        assert res.has_drawings is False


def test_sparse_meaningful_digital_text_not_treated_as_blank(tmp_path: Path) -> None:
    """Short meaningful digital pages below threshold (without visuals) stay DIGITAL_TEXT."""
    pdf_path = tmp_path / "sparse_digital.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Chapter 3: Graphs")  # 17 chars (< default 50)
    doc.save(str(pdf_path))
    doc.close()

    res = PageAnalyzer().analyze_pages(pdf_path)[0]
    assert 0 < res.char_count < 50
    assert res.has_meaningful_text is True
    assert res.has_images is False
    assert res.has_drawings is False
    assert res.classification == PageClassification.DIGITAL_TEXT
    assert res.recommended_method == ExtractionMethod.PYMUPDF


def test_multipage_pdf_mixed_types_and_one_based_numbering(tmp_path: Path) -> None:
    """Verify multi-page heterogeneous PDF preserves 1-based numbering and summary counts."""
    pdf_path = tmp_path / "heterogeneous.pdf"
    doc = pymupdf.open()

    # Page 1: Digital text
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 60), "Page One Digital Lecture Content on Relational Databases. " * 2)

    # Page 2: Blank
    doc.new_page(width=595, height=842)

    # Page 3: Scanned image
    p3 = doc.new_page(width=595, height=842)
    p3.insert_image(pymupdf.Rect(25, 25, 570, 815), pixmap=_make_rgb_pixmap(400, 600, 200))

    # Page 4: Mixed content (digital text + large figure)
    p4 = doc.new_page(width=595, height=842)
    p4.insert_text((50, 60), "Page Four Digital Commentary Accompanying Figure 1 Below. " * 2)
    p4.insert_image(pymupdf.Rect(80, 180, 500, 650), pixmap=_make_rgb_pixmap(300, 350, 170))

    # Page 5: Vector drawings only
    p5 = doc.new_page(width=595, height=842)
    p5.draw_line((50, 100), (400, 100), color=(0, 0, 0), width=2.0)

    doc.save(str(pdf_path))
    doc.close()

    summary = PageAnalyzer().analyze_document(pdf_path)
    assert isinstance(summary, DocumentAnalysisSummary)
    assert summary.total_pages == 5
    assert summary.digital_text_pages == 1
    assert summary.blank_pages == 1
    assert summary.ocr_required_pages == 2  # Page 3 (image) + Page 5 (vector drawing)
    assert summary.mixed_content_pages == 1
    assert summary.recommended_document_method == ExtractionMethod.HYBRID

    assert [p.page_number for p in summary.pages] == [1, 2, 3, 4, 5]
    assert [p.classification for p in summary.pages] == [
        PageClassification.DIGITAL_TEXT,
        PageClassification.BLANK,
        PageClassification.OCR_REQUIRED,
        PageClassification.MIXED_CONTENT,
        PageClassification.OCR_REQUIRED,
    ]


def test_configured_min_digital_text_threshold_controls_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Configured OCR_MIN_DIGITAL_TEXT_CHARS determines whether text+image pages are MIXED vs OCR."""
    pdf_path = tmp_path / "threshold_test.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # 38 characters of meaningful text + substantial image (~18% coverage)
    page.insert_text((50, 60), "Short note explaining scanned diagram.")
    page.insert_image(pymupdf.Rect(100, 180, 400, 480), pixmap=_make_rgb_pixmap(250, 250, 190))
    doc.save(str(pdf_path))
    doc.close()

    # With higher threshold (100 chars) from Settings -> OCR_REQUIRED
    monkeypatch.setenv("OCR_MIN_DIGITAL_TEXT_CHARS", "100")
    strict_settings = Settings()
    strict_res = PageAnalyzer(app_settings=strict_settings).analyze_pages(pdf_path)[0]
    assert strict_res.classification == PageClassification.OCR_REQUIRED
    assert strict_res.recommended_method == ExtractionMethod.GEMINI_OCR

    # With lower threshold (20 chars) from Settings -> MIXED_CONTENT
    monkeypatch.setenv("OCR_MIN_DIGITAL_TEXT_CHARS", "20")
    lenient_settings = Settings()
    lenient_res = PageAnalyzer(app_settings=lenient_settings).analyze_pages(pdf_path)[0]
    assert lenient_res.classification == PageClassification.MIXED_CONTENT
    assert lenient_res.recommended_method == ExtractionMethod.HYBRID


def test_pdf_parsing_error_handling(tmp_path: Path) -> None:
    """Verify missing, invalid/corrupt, and encrypted PDFs raise expected errors."""
    analyzer = PageAnalyzer()

    # 1. Missing file
    with pytest.raises(FileNotFoundError):
        analyzer.analyze_pages(tmp_path / "does_not_exist.pdf")

    # 2. Corrupt non-PDF bytes
    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_path.write_bytes(b"not a valid pdf payload")
    with pytest.raises(InvalidPDFError):
        analyzer.analyze_pages(corrupt_path)

    # 3. Encrypted password-protected PDF
    encrypted_path = tmp_path / "encrypted.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Confidential exam answers.")
    doc.save(
        str(encrypted_path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret",
        owner_pw="secret",
    )
    doc.close()

    with pytest.raises(EncryptedPDFError):
        analyzer.analyze_pages(encrypted_path)
