"""PDF Page Analyzer for hybrid digital and OCR extraction routing.

Inspects each page of an uploaded PDF using PyMuPDF (text quality, embedded
images, and vector drawings) without modifying PDFExtractor or calling Gemini.
"""

from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field
import pymupdf

from app.core.config import Settings, settings
from app.rag.extractor import EncryptedPDFError, InvalidPDFError


class PageClassification(str, Enum):
    """Classification of a PDF page's dominant content characteristics."""

    DIGITAL_TEXT = "DIGITAL_TEXT"
    OCR_REQUIRED = "OCR_REQUIRED"
    BLANK = "BLANK"
    MIXED_CONTENT = "MIXED_CONTENT"


class ExtractionMethod(str, Enum):
    """Recommended downstream extraction strategy for a single PDF page."""

    PYMUPDF = "pymupdf"
    GEMINI_OCR = "gemini_ocr"
    HYBRID = "hybrid"
    SKIP = "skip"


class PageAnalysisResult(BaseModel):
    """Structured page-level inspection output preserving 1-based page numbers."""

    page_number: int = Field(..., ge=1, description="1-based page number")
    extracted_text: str = Field(..., description="Cleaned digital text extracted by PyMuPDF")
    char_count: int = Field(..., ge=0, description="Character count of cleaned digital text")
    alnum_char_count: int = Field(
        default=0, ge=0, description="Count of alphanumeric characters in digital text"
    )
    has_meaningful_text: bool = Field(
        ..., description="Whether the extracted digital text is meaningful content"
    )
    has_images: bool = Field(..., description="Whether embedded images exist on the page")
    image_count: int = Field(..., ge=0, description="Number of embedded images on the page")
    image_coverage_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Estimated fraction of page area covered by embedded images",
    )
    has_drawings: bool = Field(..., description="Whether visible vector drawings exist on the page")
    drawing_count: int = Field(..., ge=0, description="Number of visible vector drawing paths")
    classification: PageClassification = Field(..., description="Page classification category")
    recommended_method: ExtractionMethod = Field(
        ..., description="Recommended extraction route for this page"
    )
    reason: str = Field(..., description="Explanation supporting the page classification")


class DocumentAnalysisSummary(BaseModel):
    """Aggregate analysis report across all pages of a PDF document."""

    total_pages: int = Field(..., ge=0, description="Total number of pages analyzed")
    digital_text_pages: int = Field(default=0, ge=0)
    ocr_required_pages: int = Field(default=0, ge=0)
    mixed_content_pages: int = Field(default=0, ge=0)
    blank_pages: int = Field(default=0, ge=0)
    recommended_document_method: ExtractionMethod = Field(
        ..., description="Overall recommended extraction strategy for the document"
    )
    pages: List[PageAnalysisResult] = Field(default_factory=list)


def _assess_text_quality(cleaned_text: str) -> Tuple[int, bool, bool]:
    """Evaluate alphanumeric content, meaningfulness, and encoding corruption.

    Returns:
        Tuple[int, bool, bool]: (alnum_char_count, has_meaningful_text, has_garbled_encoding)
    """
    if not cleaned_text:
        return 0, False, False

    char_count = len(cleaned_text)
    alnum_count = sum(1 for ch in cleaned_text if ch.isalnum())
    replacement_count = cleaned_text.count("\ufffd")
    control_count = sum(
        1 for ch in cleaned_text if ord(ch) < 32 and ch not in ("\n", "\r", "\t")
    )
    garbage_count = replacement_count + control_count
    garbage_ratio = garbage_count / char_count
    alnum_ratio = alnum_count / char_count

    has_garbled_encoding = replacement_count > 0 or garbage_ratio > 0.30
    # Require a baseline of alphanumeric characters and low corruption ratio;
    # avoid rejecting short equations/headings that lack large character volume.
    has_meaningful_text = (
        alnum_count >= 3
        and garbage_ratio <= 0.30
        and alnum_ratio >= 0.20
    )
    return alnum_count, has_meaningful_text, has_garbled_encoding


def _inspect_images(page: pymupdf.Page) -> Tuple[int, float, bool]:
    """Count embedded images, compute clipped page-area coverage, and report geometry availability."""
    raw_images = page.get_images(full=True) or []
    try:
        image_infos = page.get_image_info(xrefs=True) or []
    except Exception:
        image_infos = []

    image_count = max(len(raw_images), len(image_infos))
    if image_count == 0:
        return 0, 0.0, False

    page_rect = page.rect
    page_area = float(page_rect.width * page_rect.height) if page_rect else 0.0
    if page_area <= 0.0 or not image_infos:
        return image_count, 0.0, False

    covered_area = 0.0
    has_bbox = False
    for info in image_infos:
        bbox = info.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        has_bbox = True
        img_rect = pymupdf.Rect(bbox)
        clipped = img_rect & page_rect
        if not clipped.is_empty and clipped.width > 0 and clipped.height > 0:
            covered_area += float(clipped.width * clipped.height)

    coverage_ratio = min(1.0, max(0.0, covered_area / page_area))
    return image_count, round(coverage_ratio, 6), has_bbox


def _count_visible_drawings(page: pymupdf.Page) -> int:
    """Count non-trivial vector drawings while ignoring pure white background fills."""
    drawings: List[Dict[str, Any]] = page.get_drawings() or []
    if not drawings:
        return 0

    page_rect = page.rect
    page_area = float(page_rect.width * page_rect.height) if page_rect else 0.0
    visible_count = 0

    for drawing in drawings:
        stroke_color = drawing.get("color")
        fill_color = drawing.get("fill")
        rect = drawing.get("rect")

        # Skip full-page solid white background fills often emitted by PDF exporters
        if (
            stroke_color is None
            and fill_color == (1.0, 1.0, 1.0)
            and rect is not None
            and page_area > 0.0
        ):
            d_rect = pymupdf.Rect(rect)
            if (d_rect.width * d_rect.height) / page_area >= 0.90:
                continue

        # Skip completely invisible paths (neither stroke nor fill)
        if stroke_color is None and fill_color is None and not drawing.get("items"):
            continue

        visible_count += 1

    return visible_count


class PageAnalyzer:
    """Analyzes PDF pages via PyMuPDF to classify digital vs OCR-required content."""

    def __init__(
        self,
        min_digital_text_chars: Optional[int] = None,
        image_coverage_threshold: float = 0.05,
        mixed_drawing_threshold: int = 15,
        app_settings: Optional[Settings] = None,
    ) -> None:
        """Initialize the page analyzer with configurable classification thresholds.

        Args:
            min_digital_text_chars: Minimum meaningful character threshold before
                treating visual pages as OCR-required. Defaults to
                `settings.OCR_MIN_DIGITAL_TEXT_CHARS`.
            image_coverage_threshold: Minimum fraction of page area covered by
                embedded images on a digital-text page to classify it as
                MIXED_CONTENT instead of purely DIGITAL_TEXT.
            mixed_drawing_threshold: Minimum count of visible vector paths on a
                digital-text page to treat it as having mixed diagram/handwriting
                visual content.
            app_settings: Optional Settings instance for isolated configuration.
        """
        resolved_settings = app_settings or settings
        self.min_digital_text_chars = (
            max(0, min_digital_text_chars)
            if min_digital_text_chars is not None
            else resolved_settings.OCR_MIN_DIGITAL_TEXT_CHARS
        )
        self.image_coverage_threshold = max(0.0, min(1.0, image_coverage_threshold))
        self.mixed_drawing_threshold = max(1, mixed_drawing_threshold)

    def analyze_page(self, page: pymupdf.Page, page_number: int) -> PageAnalysisResult:
        """Analyze a single PyMuPDF page object and return structured classification."""
        raw_text = page.get_text("text") or ""
        cleaned_text = raw_text.strip()
        char_count = len(cleaned_text)

        alnum_count, has_meaningful_text, has_garbled_encoding = _assess_text_quality(
            cleaned_text
        )
        image_count, image_coverage, has_image_bbox = _inspect_images(page)
        drawing_count = _count_visible_drawings(page)

        has_images = image_count > 0
        has_drawings = drawing_count > 0
        has_visual_content = has_images or has_drawings
        has_sufficient_text = (
            has_meaningful_text and char_count >= self.min_digital_text_chars
        )

        # Classification decision tree
        if has_sufficient_text:
            # Substantial digital text is present; distinguish minor logos/rules vs rich visuals.
            substantial_image = has_images and (
                image_coverage >= self.image_coverage_threshold
                or not has_image_bbox  # Conservative fallback only when bbox metadata is unavailable
            )
            substantial_drawings = drawing_count >= self.mixed_drawing_threshold

            if substantial_image or substantial_drawings:
                classification = PageClassification.MIXED_CONTENT
                recommended_method = ExtractionMethod.HYBRID
                visual_parts = []
                if substantial_image:
                    visual_parts.append(
                        f"{image_count} embedded image(s) covering {image_coverage:.1%} of page"
                    )
                if substantial_drawings:
                    visual_parts.append(f"{drawing_count} vector drawing path(s)")
                reason = (
                    f"Page contains {char_count} digital characters plus substantial visual "
                    f"content ({', '.join(visual_parts)}); hybrid extraction recommended to "
                    f"preserve non-text content."
                )
            else:
                classification = PageClassification.DIGITAL_TEXT
                recommended_method = ExtractionMethod.PYMUPDF
                if has_images or has_drawings:
                    reason = (
                        f"Page contains {char_count} meaningful digital characters with only "
                        f"minor decorative visuals ({image_count} image(s) at "
                        f"{image_coverage:.1%}, {drawing_count} drawing(s))."
                    )
                else:
                    reason = (
                        f"Page contains {char_count} meaningful digital characters with no "
                        f"embedded images or drawings."
                    )

        elif has_meaningful_text and not has_visual_content:
            # Sparse but genuine digital page (e.g., short title/section page); do NOT mark blank.
            classification = PageClassification.DIGITAL_TEXT
            recommended_method = ExtractionMethod.PYMUPDF
            reason = (
                f"Page has sparse meaningful digital text ({char_count} chars < threshold "
                f"{self.min_digital_text_chars}) and no visual content; retaining as digital text."
            )

        elif has_visual_content or has_garbled_encoding:
            # Image scans, vector handwriting, or corrupted font text with insufficient meaningful text.
            classification = PageClassification.OCR_REQUIRED
            recommended_method = ExtractionMethod.GEMINI_OCR
            cues = []
            if has_images:
                cues.append(f"{image_count} embedded image(s)")
            if has_drawings:
                cues.append(f"{drawing_count} vector drawing path(s)")
            if has_garbled_encoding:
                cues.append("garbled/corrupted digital text encoding")
            reason = (
                f"Page lacks sufficient meaningful digital text ({char_count} chars, "
                f"threshold={self.min_digital_text_chars}) and contains "
                f"{', '.join(cues)}; OCR required."
            )

        else:
            # Truly blank (zero text or non-meaningful punctuation/whitespace only, zero visuals).
            classification = PageClassification.BLANK
            recommended_method = ExtractionMethod.SKIP
            reason = (
                "Page contains no meaningful digital text, no embedded images, and no "
                "visible vector drawings."
            )

        return PageAnalysisResult(
            page_number=page_number,
            extracted_text=cleaned_text,
            char_count=char_count,
            alnum_char_count=alnum_count,
            has_meaningful_text=has_meaningful_text,
            has_images=has_images,
            image_count=image_count,
            image_coverage_ratio=image_coverage,
            has_drawings=has_drawings,
            drawing_count=drawing_count,
            classification=classification,
            recommended_method=recommended_method,
            reason=reason,
        )

    def analyze_pages(self, pdf_path: Path) -> List[PageAnalysisResult]:
        """Inspect every page of a PDF file and return 1-based PageAnalysisResult items.

        Raises:
            FileNotFoundError: If the PDF file does not exist.
            InvalidPDFError: If the file cannot be opened as a valid PDF.
            EncryptedPDFError: If the PDF is encrypted or password-protected.
        """
        resolved_path = Path(pdf_path).resolve()
        if not resolved_path.exists():
            raise FileNotFoundError(f"PDF file not found at: {resolved_path}")

        try:
            doc = pymupdf.open(str(resolved_path))
        except Exception as exc:
            raise InvalidPDFError(f"Failed to open PDF document: {exc}") from exc

        try:
            if doc.is_encrypted:
                raise EncryptedPDFError(
                    "The PDF document is encrypted or password-protected and cannot be analyzed."
                )

            results: List[PageAnalysisResult] = []
            for page_index in range(len(doc)):
                page_num = page_index + 1
                results.append(self.analyze_page(doc[page_index], page_num))
            return results
        finally:
            doc.close()

    def analyze_document(self, pdf_path: Path) -> DocumentAnalysisSummary:
        """Analyze all pages of a PDF and return both per-page results and summary counts."""
        pages = self.analyze_pages(pdf_path)

        digital_count = sum(
            1 for p in pages if p.classification == PageClassification.DIGITAL_TEXT
        )
        ocr_count = sum(
            1 for p in pages if p.classification == PageClassification.OCR_REQUIRED
        )
        mixed_count = sum(
            1 for p in pages if p.classification == PageClassification.MIXED_CONTENT
        )
        blank_count = sum(
            1 for p in pages if p.classification == PageClassification.BLANK
        )

        if mixed_count > 0 or (digital_count > 0 and ocr_count > 0):
            overall_method = ExtractionMethod.HYBRID
        elif ocr_count > 0:
            overall_method = ExtractionMethod.GEMINI_OCR
        elif digital_count > 0:
            overall_method = ExtractionMethod.PYMUPDF
        else:
            overall_method = ExtractionMethod.SKIP

        return DocumentAnalysisSummary(
            total_pages=len(pages),
            digital_text_pages=digital_count,
            ocr_required_pages=ocr_count,
            mixed_content_pages=mixed_count,
            blank_pages=blank_count,
            recommended_document_method=overall_method,
            pages=pages,
        )
