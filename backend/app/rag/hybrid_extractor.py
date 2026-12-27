"""Hybrid PDF Extractor combining PyMuPDF, PageAnalyzer, and GeminiOCRService.

Orchestrates page-level inspection and extraction:
- DIGITAL_TEXT pages use PyMuPDF digital text directly (no Gemini call).
- OCR_REQUIRED pages are rendered with PyMuPDF and transcribed via GeminiOCRService.
- MIXED_CONTENT pages retain PyMuPDF digital text and append deduplicated OCR text.
- BLANK pages are skipped while preserving original 1-based page numbering.

Standalone in Phase 2.4 (not yet integrated into DocumentProcessingService or API routes).
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field
import pymupdf

from app.core.config import Settings, settings
from app.rag.extractor import EncryptedPDFError, ExtractionError, InvalidPDFError
from app.rag.page_analyzer import ExtractionMethod, PageAnalysisResult, PageAnalyzer, PageClassification
from app.schemas.chunk import ExtractedPage
from app.services.gemini_ocr_service import (
    GeminiOCRError,
    GeminiOCRDisabledError,
    GeminiOCRService,
    MAX_INLINE_IMAGE_BYTES,
    get_gemini_ocr_service,
)

logger = logging.getLogger(__name__)

# Conservative inline render cap under Gemini's 20 MiB limit
DEFAULT_MAX_RENDER_BYTES = min(15 * 1024 * 1024, MAX_INLINE_IMAGE_BYTES)


class HybridExtractionError(ExtractionError):
    """Raised in strict mode or on fatal hybrid extraction failures."""

    def __init__(
        self,
        message: str,
        *,
        result: Optional["HybridExtractionResult"] = None,
    ) -> None:
        super().__init__(message)
        self.result = result


class PageRenderError(ExtractionError):
    """Raised when rendering a PDF page to an image buffer fails or exceeds size caps."""
    pass


class HybridExtractedPage(ExtractedPage):
    """Extracted page compatible with PageAwareChunker plus hybrid OCR provenance."""

    classification: PageClassification = Field(
        ..., description="PageAnalyzer classification for this page"
    )
    extraction_method: str = Field(
        ..., description="Extraction method applied ('pymupdf', 'gemini_ocr', 'hybrid', 'skip')"
    )
    ocr_status: str = Field(
        ...,
        description="Page OCR state ('not_required', 'completed', 'failed', 'disabled', 'skipped')",
    )
    ocr_retry_count: int = Field(
        default=0, ge=0, description="Number of OCR retries executed for this page"
    )
    ocr_model_name: Optional[str] = Field(
        default=None, description="Gemini OCR model used when OCR ran"
    )
    error_code: Optional[str] = Field(
        default=None, description="Error code if rendering or OCR failed for this page"
    )
    error_message: Optional[str] = Field(
        default=None, description="Sanitized error message if rendering or OCR failed"
    )
    processing_duration_seconds: float = Field(
        default=0.0, ge=0.0, description="OCR duration in seconds when OCR was invoked"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Detailed per-page inspection, render, and mixed-merge provenance",
    )


class HybridExtractionResult(BaseModel):
    """Unified extraction result preserving page order, chunker compatibility, and provenance."""

    total_pages: int = Field(..., ge=0)
    total_characters: int = Field(default=0, ge=0)
    success: bool = Field(
        ...,
        description="True only when all required extractions completed without failure and text exists",
    )
    document_extraction_method: str = Field(
        ..., description="Aggregate document extraction method ('pymupdf', 'gemini_ocr', 'hybrid', 'skip')"
    )
    document_ocr_status: str = Field(
        ...,
        description="Document OCR state ('not_required', 'completed', 'partial', 'failed', 'disabled', 'skipped')",
    )
    total_ocr_retries: int = Field(default=0, ge=0)
    failed_ocr_pages: List[int] = Field(default_factory=list)
    pages: List[HybridExtractedPage] = Field(default_factory=list)

    def to_extracted_pages(self) -> List[ExtractedPage]:
        """Convert to plain base ExtractedPage instances for strict legacy callers."""
        return [
            ExtractedPage(
                page_number=p.page_number,
                text=p.text,
                char_count=p.char_count,
            )
            for p in self.pages
        ]

    def to_document_metadata(self) -> Dict[str, Any]:
        """Serialize document- and page-level provenance for DocumentModel.page_extraction_metadata."""
        return {
            "total_pages": self.total_pages,
            "total_characters": self.total_characters,
            "document_extraction_method": self.document_extraction_method,
            "document_ocr_status": self.document_ocr_status,
            "total_ocr_retries": self.total_ocr_retries,
            "failed_ocr_pages": list(self.failed_ocr_pages),
            "pages": {
                str(p.page_number): {
                    "classification": p.classification.value,
                    "extraction_method": p.extraction_method,
                    "ocr_status": p.ocr_status,
                    "ocr_retry_count": p.ocr_retry_count,
                    "char_count": p.char_count,
                    "ocr_model_name": p.ocr_model_name,
                    "error_code": p.error_code,
                    **p.metadata,
                }
                for p in self.pages
            },
        }


def _normalize_for_dedup(line: str) -> str:
    """Normalize whitespace and casing for duplicate comparison across mixed-page sources."""
    return " ".join(line.strip().split()).casefold()


def _merge_mixed_page_text(
    digital_text: str,
    ocr_text: str,
) -> Tuple[str, Dict[str, Any]]:
    """Combine PyMuPDF digital text with non-duplicate OCR-transcribed visual text.

    Preserves all digital text verbatim first, then appends OCR lines not already
    present in the digital layer to avoid silent loss of handwritten/diagram text
    while reducing duplicate full-page repetition.

    Limitation:
        Gemini OCR transcribes the entire rendered page image, so stylized or
        heavily reformatted copies of digital sentences (or mathematical tables
        formatted differently in Markdown) may still appear in OCR output if exact
        normalized line matching differs from PyMuPDF's layout stream. Retaining
        potentially distinct lines conservatively favors recall over dropping text.
    """
    clean_digital = digital_text.strip()
    clean_ocr = ocr_text.strip()

    if not clean_ocr:
        return clean_digital, {
            "digital_chars": len(clean_digital),
            "ocr_raw_chars": 0,
            "novel_ocr_chars": 0,
            "deduplicated_lines": 0,
        }

    if not clean_digital:
        return clean_ocr, {
            "digital_chars": 0,
            "ocr_raw_chars": len(clean_ocr),
            "novel_ocr_chars": len(clean_ocr),
            "deduplicated_lines": 0,
        }

    digital_norm_full = _normalize_for_dedup(clean_digital)
    digital_norm_lines = {
        _normalize_for_dedup(ln)
        for ln in clean_digital.splitlines()
        if ln.strip()
    }

    novel_lines: List[str] = []
    dedup_count = 0
    for raw_line in clean_ocr.splitlines():
        stripped = raw_line.rstrip()
        if not stripped.strip():
            # Keep single blank separator lines only when accumulating novel lines
            if novel_lines and novel_lines[-1] != "":
                novel_lines.append("")
            continue

        norm_line = _normalize_for_dedup(stripped)
        is_exact_line_dup = norm_line in digital_norm_lines
        is_substring_dup = len(norm_line) >= 12 and norm_line in digital_norm_full
        if is_exact_line_dup or is_substring_dup:
            dedup_count += 1
            continue
        novel_lines.append(stripped)

    while novel_lines and novel_lines[-1] == "":
        novel_lines.pop()

    novel_ocr_text = "\n".join(novel_lines).strip()
    if not novel_ocr_text:
        return clean_digital, {
            "digital_chars": len(clean_digital),
            "ocr_raw_chars": len(clean_ocr),
            "novel_ocr_chars": 0,
            "deduplicated_lines": dedup_count,
        }

    combined = f"{clean_digital}\n\n{novel_ocr_text}"
    return combined, {
        "digital_chars": len(clean_digital),
        "ocr_raw_chars": len(clean_ocr),
        "novel_ocr_chars": len(novel_ocr_text),
        "deduplicated_lines": dedup_count,
    }


def _render_page_image(
    page: pymupdf.Page,
    dpi: int,
    max_bytes: int = DEFAULT_MAX_RENDER_BYTES,
) -> Tuple[bytes, str, int]:
    """Render a PyMuPDF page to PNG (or JPEG fallback) bytes within size guardrails.

    Returns:
        Tuple[bytes, str, int]: (image_bytes, mime_type, effective_dpi)
    """
    effective_dpi = max(72, dpi)
    candidate_dpis = [effective_dpi]
    if effective_dpi > 120:
        candidate_dpis.append(max(72, effective_dpi // 2))

    last_size = 0
    for try_dpi in candidate_dpis:
        pix = None
        try:
            pix = page.get_pixmap(dpi=try_dpi, alpha=False)
            png_bytes = pix.tobytes("png")
            last_size = len(png_bytes)
            if 0 < last_size <= max_bytes:
                return png_bytes, "image/png", try_dpi

            jpeg_bytes = pix.tobytes("jpeg")
            last_size = len(jpeg_bytes)
            if 0 < last_size <= max_bytes:
                return jpeg_bytes, "image/jpeg", try_dpi
        except Exception as exc:
            raise PageRenderError(
                f"Failed to render PDF page at {try_dpi} DPI: {exc}"
            ) from exc
        finally:
            pix = None

    raise PageRenderError(
        f"Rendered page image ({last_size} bytes) exceeds maximum limit of {max_bytes} bytes."
    )


class HybridPDFExtractor:
    """Extracts page-aware text by routing each PDF page between PyMuPDF and Gemini OCR."""

    def __init__(
        self,
        page_analyzer: Optional[PageAnalyzer] = None,
        ocr_service: Optional[GeminiOCRService] = None,
        app_settings: Optional[Settings] = None,
        max_render_bytes: int = DEFAULT_MAX_RENDER_BYTES,
    ) -> None:
        """Initialize the hybrid extractor with injectable analyzer, OCR service, and settings."""
        self.settings = app_settings or settings
        self.page_analyzer = page_analyzer or PageAnalyzer(app_settings=self.settings)
        self.ocr_service = ocr_service or (
            GeminiOCRService(app_settings=self.settings)
            if app_settings is not None
            else get_gemini_ocr_service()
        )
        self.max_render_bytes = max(1024, max_render_bytes)

    def _run_page_ocr(
        self,
        page: pymupdf.Page,
        page_number: int,
    ) -> Tuple[Optional[str], str, int, Optional[str], Optional[str], Optional[str], float, Dict[str, Any]]:
        """Render an OCR-eligible page and invoke GeminiOCRService.

        Returns:
            (ocr_text, ocr_status, retry_count, model_name, error_code, error_msg, duration_s, meta)
        """
        if not self.settings.GEMINI_OCR_ENABLED:
            return (
                None,
                "disabled",
                0,
                None,
                "ocr_disabled",
                "Gemini OCR is disabled by configuration.",
                0.0,
                {"render_skipped": True},
            )

        try:
            image_bytes, mime_type, used_dpi = _render_page_image(
                page=page,
                dpi=self.settings.GEMINI_OCR_DPI,
                max_bytes=self.max_render_bytes,
            )
        except Exception as render_exc:
            logger.warning(
                "PDF page rendering failed for page %d: %s",
                page_number,
                render_exc,
            )
            return (
                None,
                "failed",
                0,
                None,
                "page_render_error",
                str(render_exc),
                0.0,
                {},
            )

        render_meta = {
            "render_dpi": used_dpi,
            "render_mime_type": mime_type,
            "render_bytes": len(image_bytes),
        }

        try:
            ocr_result = self.ocr_service.transcribe_page_image(
                image_bytes=image_bytes,
                mime_type=mime_type,
                page_number=page_number,
            )
            return (
                ocr_result.extracted_text,
                ocr_result.status,
                ocr_result.retry_count,
                ocr_result.model_name,
                None,
                None,
                ocr_result.processing_duration_seconds,
                render_meta,
            )
        except GeminiOCRDisabledError as disabled_exc:
            return (
                None,
                "disabled",
                0,
                None,
                disabled_exc.error_code,
                str(disabled_exc),
                0.0,
                render_meta,
            )
        except GeminiOCRError as ocr_exc:
            logger.warning(
                "Gemini OCR failed on page %d (%s, retries=%d): %s",
                page_number,
                ocr_exc.error_code,
                ocr_exc.retry_count,
                ocr_exc,
            )
            return (
                None,
                "failed",
                ocr_exc.retry_count,
                self.settings.GEMINI_OCR_MODEL_NAME,
                ocr_exc.error_code,
                str(ocr_exc),
                0.0,
                render_meta,
            )

    def _process_single_page(
        self,
        page: pymupdf.Page,
        page_number: int,
    ) -> HybridExtractedPage:
        """Analyze one page and execute its recommended extraction path."""
        analysis: PageAnalysisResult = self.page_analyzer.analyze_page(page, page_number)
        base_meta: Dict[str, Any] = {
            "digital_char_count": analysis.char_count,
            "image_count": analysis.image_count,
            "image_coverage_ratio": analysis.image_coverage_ratio,
            "drawing_count": analysis.drawing_count,
            "reason": analysis.reason,
        }

        if analysis.classification == PageClassification.DIGITAL_TEXT:
            return HybridExtractedPage(
                page_number=page_number,
                text=analysis.extracted_text,
                char_count=analysis.char_count,
                classification=analysis.classification,
                extraction_method=ExtractionMethod.PYMUPDF.value,
                ocr_status="not_required",
                ocr_retry_count=0,
                metadata=base_meta,
            )

        if analysis.classification == PageClassification.BLANK:
            return HybridExtractedPage(
                page_number=page_number,
                text="",
                char_count=0,
                classification=analysis.classification,
                extraction_method=ExtractionMethod.SKIP.value,
                ocr_status="skipped",
                ocr_retry_count=0,
                metadata=base_meta,
            )

        # OCR_REQUIRED or MIXED_CONTENT: invoke bounded page rendering + Gemini OCR
        (
            ocr_text,
            ocr_status,
            retry_count,
            model_name,
            err_code,
            err_msg,
            duration_s,
            ocr_meta,
        ) = self._run_page_ocr(page=page, page_number=page_number)
        combined_meta = {**base_meta, **ocr_meta}

        if analysis.classification == PageClassification.OCR_REQUIRED:
            final_text = ocr_text if ocr_text is not None else ""
            return HybridExtractedPage(
                page_number=page_number,
                text=final_text,
                char_count=len(final_text),
                classification=analysis.classification,
                extraction_method=ExtractionMethod.GEMINI_OCR.value,
                ocr_status=ocr_status,
                ocr_retry_count=retry_count,
                ocr_model_name=model_name,
                error_code=err_code,
                error_message=err_msg,
                processing_duration_seconds=duration_s,
                metadata=combined_meta,
            )

        # MIXED_CONTENT: keep digital text intact and merge novel visual OCR content
        if ocr_text is not None:
            merged_text, merge_meta = _merge_mixed_page_text(
                analysis.extracted_text, ocr_text
            )
            combined_meta["mixed_merge"] = merge_meta
            return HybridExtractedPage(
                page_number=page_number,
                text=merged_text,
                char_count=len(merged_text),
                classification=analysis.classification,
                extraction_method=ExtractionMethod.HYBRID.value,
                ocr_status=ocr_status,
                ocr_retry_count=retry_count,
                ocr_model_name=model_name,
                processing_duration_seconds=duration_s,
                metadata=combined_meta,
            )

        # MIXED_CONTENT where OCR failed or was disabled: retain digital text, mark failure honestly
        return HybridExtractedPage(
            page_number=page_number,
            text=analysis.extracted_text,
            char_count=analysis.char_count,
            classification=analysis.classification,
            extraction_method=ExtractionMethod.PYMUPDF.value,
            ocr_status=ocr_status,
            ocr_retry_count=retry_count,
            ocr_model_name=model_name,
            error_code=err_code,
            error_message=err_msg,
            processing_duration_seconds=duration_s,
            metadata=combined_meta,
        )

    @staticmethod
    def _summarize_document_status(
        pages: List[HybridExtractedPage],
    ) -> Tuple[bool, str, str, int, List[int]]:
        """Compute deterministic document-level extraction method, OCR status, and failure list."""
        total_chars = sum(p.char_count for p in pages)
        total_retries = sum(p.ocr_retry_count for p in pages)
        failed_pages = [
            p.page_number
            for p in pages
            if p.ocr_status in ("failed", "disabled")
        ]

        non_skip_methods = {
            p.extraction_method
            for p in pages
            if p.extraction_method != ExtractionMethod.SKIP.value
        }
        has_ocr_eligible = any(
            p.classification in (PageClassification.OCR_REQUIRED, PageClassification.MIXED_CONTENT)
            for p in pages
        )

        if not non_skip_methods:
            doc_method = ExtractionMethod.SKIP.value
        elif "hybrid" in non_skip_methods or (
            ExtractionMethod.PYMUPDF.value in non_skip_methods
            and ExtractionMethod.GEMINI_OCR.value in non_skip_methods
        ):
            doc_method = ExtractionMethod.HYBRID.value
        elif ExtractionMethod.GEMINI_OCR.value in non_skip_methods:
            doc_method = ExtractionMethod.GEMINI_OCR.value
        else:
            doc_method = ExtractionMethod.PYMUPDF.value

        disabled_pages = [p for p in pages if p.ocr_status == "disabled"]
        hard_failed_pages = [p for p in pages if p.ocr_status == "failed"]

        if not has_ocr_eligible:
            doc_ocr_status = "not_required" if total_chars > 0 else "skipped"
            success = total_chars > 0
        elif not failed_pages:
            doc_ocr_status = "completed"
            success = total_chars > 0
        elif disabled_pages and not hard_failed_pages and total_chars == 0:
            doc_ocr_status = "disabled"
            success = False
        elif total_chars > 0:
            doc_ocr_status = "partial"
            success = False
        else:
            doc_ocr_status = "failed"
            success = False

        return success, doc_method, doc_ocr_status, total_retries, failed_pages

    def extract_pages(
        self,
        pdf_path: Path,
        *,
        strict: bool = False,
    ) -> HybridExtractionResult:
        """Analyze and extract text page-by-page from a PDF using PyMuPDF and Gemini OCR.

        Args:
            pdf_path: Path to the PDF document on disk (kept strictly read-only).
            strict: When True, raise HybridExtractionError if any OCR page fails/is disabled
                or if zero characters are extracted across the document.

        Returns:
            HybridExtractionResult: Unified ordered pages and extraction provenance.

        Raises:
            FileNotFoundError: If the PDF file does not exist.
            InvalidPDFError: If the file cannot be parsed as a valid PDF.
            EncryptedPDFError: If the PDF is encrypted or password-protected.
            HybridExtractionError: When `strict=True` and extraction is incomplete or empty.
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
                    "The PDF document is encrypted or password-protected and cannot be extracted."
                )

            extracted_pages: List[HybridExtractedPage] = []
            # Sequential, deterministic processing avoids unbounded parallel Gemini calls
            # and strictly preserves page ordering 1..N.
            for page_index in range(len(doc)):
                page_num = page_index + 1
                extracted_pages.append(
                    self._process_single_page(doc[page_index], page_num)
                )
        finally:
            doc.close()

        total_chars = sum(p.char_count for p in extracted_pages)
        (
            success,
            doc_method,
            doc_ocr_status,
            total_retries,
            failed_pages,
        ) = self._summarize_document_status(extracted_pages)

        result = HybridExtractionResult(
            total_pages=len(extracted_pages),
            total_characters=total_chars,
            success=success,
            document_extraction_method=doc_method,
            document_ocr_status=doc_ocr_status,
            total_ocr_retries=total_retries,
            failed_ocr_pages=failed_pages,
            pages=extracted_pages,
        )

        if strict and not result.success:
            raise HybridExtractionError(
                f"Hybrid extraction incomplete (status={doc_ocr_status}, failed_pages={failed_pages}).",
                result=result,
            )

        return result
