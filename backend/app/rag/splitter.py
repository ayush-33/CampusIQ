"""Page-aware recursive character text splitter.

Splits extracted PDF pages into overlapping chunks while strictly preserving
page-level metadata and citation provenance.
"""

from typing import List, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.schemas.chunk import DocumentChunk, ExtractedPage


class PageAwareChunker:
    """Chunks documents page-by-page to guarantee unambiguous citation provenance."""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> None:
        self.chunk_size = chunk_size if chunk_size is not None else settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
            keep_separator=True,
        )

    def chunk_pages(
        self,
        pages: List[ExtractedPage],
        document_id: str,
        document_name: str,
    ) -> List[DocumentChunk]:
        """Splits extracted pages into chunks with full metadata provenance.

        Each page is chunked independently to ensure that chunks never span across page
        boundaries. Empty or whitespace-only pages are skipped without creating empty chunks.

        Args:
            pages: List of ExtractedPage objects.
            document_id: Unique document identifier.
            document_name: Original filename of the document.

        Returns:
            List[DocumentChunk]: Ordered list of text chunks with deterministic IDs.
        """
        chunks: List[DocumentChunk] = []
        global_chunk_index = 0  # 0-based sequential index across the document

        for page in pages:
            # Skip empty or whitespace-only pages without creating empty chunks
            if not page.text or not page.text.strip():
                continue

            page_splits = self.splitter.split_text(page.text)

            for split_text in page_splits:
                cleaned_chunk_text = split_text.strip()
                if not cleaned_chunk_text:
                    continue

                chunk_id = f"{document_id}_p{page.page_number}_c{global_chunk_index}"

                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        document_name=document_name,
                        page_number=page.page_number,
                        chunk_index=global_chunk_index,
                        text=cleaned_chunk_text,
                        char_count=len(cleaned_chunk_text),
                    )
                )
                global_chunk_index += 1

        return chunks
