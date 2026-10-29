"""PDF Text Extractor using PyMuPDF.

Provides robust, page-aware text extraction from stored academic PDF documents.
Decoupled from FastAPI and HTTP concerns.
"""

from pathlib import Path
from typing import List
import pymupdf

from app.schemas.chunk import ExtractedPage


class ExtractionError(Exception):
    """Base exception for PDF text extraction operations."""
    pass


class InvalidPDFError(ExtractionError):
    """Raised when a file cannot be parsed as a valid PDF."""
    pass


class EncryptedPDFError(ExtractionError):
    """Raised when a PDF is password-protected or encrypted."""
    pass


class NoTextExtractedError(ExtractionError):
    """Raised when a PDF contains no extractable text (e.g. scanned images without OCR)."""
    pass


class PDFExtractor:
    """Extracts text page-by-page from PDF documents using PyMuPDF."""

    @staticmethod
    def extract_pages(pdf_path: Path) -> List[ExtractedPage]:
        """Extracts text from each page of a PDF document.

        Args:
            pdf_path: Absolute path to the stored PDF file.

        Returns:
            List[ExtractedPage]: Extracted text per page with 1-based page numbers.

        Raises:
            FileNotFoundError: If the PDF file does not exist.
            EncryptedPDFError: If the PDF is password-protected.
            InvalidPDFError: If the document is corrupted or not a valid PDF.
            NoTextExtractedError: If no extractable text is found across any page.
        """
        resolved_path = Path(pdf_path).resolve()
        if not resolved_path.exists():
            raise FileNotFoundError(f"PDF file not found at: {resolved_path}")

        try:
            doc = pymupdf.open(str(resolved_path))
        except Exception as exc:
            raise InvalidPDFError(f"Failed to open PDF document: {exc}") from exc

        try:
            # Check for encryption
            if doc.is_encrypted:
                raise EncryptedPDFError(
                    "The PDF document is encrypted or password-protected and cannot be processed."
                )

            extracted_pages: List[ExtractedPage] = []
            total_text_length = 0

            for page_index in range(len(doc)):
                page_num = page_index + 1  # 1-based page numbering
                page = doc[page_index]

                # Extract text while preserving layout paragraphs
                raw_text = page.get_text("text") or ""
                cleaned_text = raw_text.strip()

                char_count = len(cleaned_text)
                total_text_length += char_count

                extracted_pages.append(
                    ExtractedPage(
                        page_number=page_num,
                        text=cleaned_text,
                        char_count=char_count,
                    )
                )

            if total_text_length == 0:
                raise NoTextExtractedError(
                    "PDF contains no extractable text. Scanned document OCR is not supported in this phase."
                )

            return extracted_pages

        finally:
            doc.close()
