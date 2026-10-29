"""Document Processing Service.

Coordinates PDF text extraction, page-aware chunking, and atomic chunk persistence.
Decoupled from FastAPI request/response handling.
"""

import json
import os
from pathlib import Path
import tempfile
from typing import List, Optional

from app.core.config import settings
from app.rag.extractor import PDFExtractor
from app.rag.splitter import PageAwareChunker
from app.schemas.chunk import DocumentChunk, ProcessingSummary
from app.services.document_service import DocumentService, get_document_service


class DocumentProcessingService:
    """Orchestrates document text extraction, chunking, and chunk storage."""

    def __init__(
        self,
        document_service: Optional[DocumentService] = None,
        chunks_dir: Optional[Path] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> None:
        self.document_service = document_service or get_document_service()
        self.chunks_dir = (chunks_dir or settings.CHUNKS_DIR).resolve()
        self.chunker = PageAwareChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        # Ensure chunks directory exists
        self.chunks_dir.mkdir(parents=True, exist_ok=True)

    def _get_chunk_file_path(self, document_id: str) -> Path:
        """Returns the destination file path for a document's serialized chunks."""
        return self.chunks_dir / f"{document_id}.json"

    def _save_chunks_atomic(self, document_id: str, chunks: List[DocumentChunk]) -> Path:
        """Atomically saves chunks to a per-document JSON file using a temp file.

        Guarantees that partial writes will never corrupt or leave orphaned data.
        """
        dest_path = self._get_chunk_file_path(document_id)
        target_dir = dest_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)

        payload = [chunk.model_dump() for chunk in chunks]

        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=target_dir,
            delete=False,
            encoding="utf-8",
            suffix=".tmp",
        ) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(payload, tmp, indent=2, ensure_ascii=False)
            tmp.flush()
            os.fsync(tmp.fileno())

        os.replace(tmp_path, dest_path)
        return dest_path

    def process_document(self, document_id: str) -> ProcessingSummary:
        """Extracts text from a stored document, chunks it, and atomically persists chunks.

        The original uploaded PDF is kept strictly read-only and unmodified.

        Args:
            document_id: The unique document identifier.

        Returns:
            ProcessingSummary: Summary statistics of the extraction and chunking process.

        Raises:
            DocumentNotFoundError: If document record or physical PDF is missing.
            EncryptedPDFError: If the PDF is encrypted/password-protected.
            InvalidPDFError: If the file is not a valid PDF.
            NoTextExtractedError: If no extractable text is present.
        """
        # 1. Locate document and resolve trusted storage path
        record = self.document_service.get_document_record(document_id)
        pdf_path = self.document_service.get_document_path(document_id)
        document_name = record["filename"]

        # 2. Extract text page-by-page (PyMuPDF)
        extracted_pages = PDFExtractor.extract_pages(pdf_path)

        # 3. Chunk pages independently preserving page metadata
        chunks = self.chunker.chunk_pages(
            pages=extracted_pages,
            document_id=document_id,
            document_name=document_name,
        )

        # 4. Atomic chunk persistence
        self._save_chunks_atomic(document_id, chunks)

        total_characters = sum(p.char_count for p in extracted_pages)

        return ProcessingSummary(
            document_id=document_id,
            document_name=document_name,
            total_pages=len(extracted_pages),
            total_chunks=len(chunks),
            total_characters=total_characters,
        )

    def get_chunks(self, document_id: str) -> List[DocumentChunk]:
        """Retrieves previously generated chunks for a document.

        Args:
            document_id: The document identifier.

        Returns:
            List[DocumentChunk]: List of chunks, or empty list if not yet processed.
        """
        chunk_file = self._get_chunk_file_path(document_id)
        if not chunk_file.exists():
            return []

        try:
            with open(chunk_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return [DocumentChunk(**item) for item in data]
        except Exception:
            return []


# Global singleton instance for FastAPI dependency injection
default_processing_service = DocumentProcessingService()


def get_document_processing_service() -> DocumentProcessingService:
    """FastAPI dependency provider for DocumentProcessingService."""
    return default_processing_service
