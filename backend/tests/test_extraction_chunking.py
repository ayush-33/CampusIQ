"""Unit and integration tests for PDF text extraction, page-aware chunking, and processing service."""

import hashlib
from pathlib import Path
import pytest
import pymupdf

from app.rag.extractor import (
    EncryptedPDFError,
    InvalidPDFError,
    NoTextExtractedError,
    PDFExtractor,
)
from app.rag.splitter import PageAwareChunker
from app.schemas.chunk import ExtractedPage
from app.services.document_processing_service import DocumentProcessingService
from app.services.document_service import DocumentNotFoundError, DocumentService


def create_sample_pdf(
    path: Path,
    pages_text: list[str],
    password: str | None = None,
) -> Path:
    """Helper creating a real, valid PDF document using PyMuPDF for testing."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((50, 50), text)

    if password:
        doc.save(
            str(path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw=password,
        )
    else:
        doc.save(str(path))
    doc.close()
    return path


# ==============================================================================
# PDF Extractor Tests
# ==============================================================================


def test_extract_single_page_pdf(tmp_path: Path):
    """Verify text extraction from a 1-page PDF document."""
    pdf_path = create_sample_pdf(tmp_path / "single.pdf", ["Operating Systems Concepts - Chapter 1"])
    pages = PDFExtractor.extract_pages(pdf_path)

    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert "Operating Systems Concepts" in pages[0].text
    assert pages[0].char_count == len(pages[0].text)


def test_extract_multipage_pdf(tmp_path: Path):
    """Verify page-by-page extraction with accurate 1-based page numbers."""
    page_texts = [
        "First Page: Computer Architecture and Microprocessors.",
        "Second Page: Instruction Set Architecture (ISA) Details.",
        "Third Page: Pipelining and Cache Memory Hierarchy.",
    ]
    pdf_path = create_sample_pdf(tmp_path / "multi.pdf", page_texts)
    pages = PDFExtractor.extract_pages(pdf_path)

    assert len(pages) == 3
    for i, expected_text in enumerate(page_texts, start=1):
        assert pages[i - 1].page_number == i
        assert expected_text in pages[i - 1].text


def test_extract_pdf_with_blank_page(tmp_path: Path):
    """Verify that a multi-page PDF with a blank middle page preserves page numbers."""
    page_texts = [
        "First Page with content.",
        "",  # Blank page
        "Third Page with content.",
    ]
    pdf_path = create_sample_pdf(tmp_path / "with_blank.pdf", page_texts)
    pages = PDFExtractor.extract_pages(pdf_path)

    assert len(pages) == 3
    assert pages[0].page_number == 1
    assert pages[0].char_count > 0

    assert pages[1].page_number == 2
    assert pages[1].char_count == 0
    assert pages[1].text == ""

    assert pages[2].page_number == 3
    assert pages[2].char_count > 0


def test_extract_textless_pdf_raises_error(tmp_path: Path):
    """Verify that a document containing only blank pages raises NoTextExtractedError."""
    pdf_path = create_sample_pdf(tmp_path / "blank.pdf", ["", "   \n\t  "])
    with pytest.raises(NoTextExtractedError):
        PDFExtractor.extract_pages(pdf_path)


def test_extract_encrypted_pdf_raises_error(tmp_path: Path):
    """Verify that password-protected PDFs raise EncryptedPDFError."""
    pdf_path = create_sample_pdf(
        tmp_path / "protected.pdf",
        ["Top Secret Algorithm Notes"],
        password="secret_passphrase",
    )
    with pytest.raises(EncryptedPDFError):
        PDFExtractor.extract_pages(pdf_path)


def test_extract_invalid_pdf_raises_error(tmp_path: Path):
    """Verify that a non-PDF or corrupt file raises InvalidPDFError."""
    corrupt_file = tmp_path / "corrupt.pdf"
    corrupt_file.write_bytes(b"Corrupted random bytes that do not form a PDF")

    with pytest.raises(InvalidPDFError):
        PDFExtractor.extract_pages(corrupt_file)


def test_extract_missing_pdf_raises_error(tmp_path: Path):
    """Verify that a missing file raises FileNotFoundError."""
    missing_path = tmp_path / "non_existent.pdf"
    with pytest.raises(FileNotFoundError):
        PDFExtractor.extract_pages(missing_path)


def test_original_pdf_file_integrity(tmp_path: Path):
    """Verify that text extraction does not alter, rename, or touch the original PDF file."""
    pdf_path = create_sample_pdf(tmp_path / "immutable.pdf", ["Important Lecture Notes"])
    initial_bytes = pdf_path.read_bytes()
    initial_hash = hashlib.sha256(initial_bytes).hexdigest()

    # Perform extraction
    pages = PDFExtractor.extract_pages(pdf_path)
    assert len(pages) == 1

    post_bytes = pdf_path.read_bytes()
    post_hash = hashlib.sha256(post_bytes).hexdigest()

    assert initial_hash == post_hash
    assert initial_bytes == post_bytes


# ==============================================================================
# Page-Aware Chunker Tests
# ==============================================================================


def test_chunking_short_page():
    """Verify that text shorter than chunk size produces a single chunk."""
    chunker = PageAwareChunker(chunk_size=500, chunk_overlap=50)
    pages = [
        ExtractedPage(page_number=1, text="Short academic paragraph.", char_count=26)
    ]
    chunks = chunker.chunk_pages(pages, "doc_1", "notes.pdf")

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "doc_1_p1_c0"
    assert chunks[0].document_id == "doc_1"
    assert chunks[0].document_name == "notes.pdf"
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == "Short academic paragraph."


def test_chunking_long_page_creates_multiple_chunks():
    """Verify that text exceeding chunk size produces multiple overlapping chunks."""
    chunker = PageAwareChunker(chunk_size=100, chunk_overlap=20)
    # Generate ~350 characters of text
    long_text = "Data structures represent organized collections of data items. " * 6
    pages = [
        ExtractedPage(page_number=1, text=long_text, char_count=len(long_text))
    ]
    chunks = chunker.chunk_pages(pages, "doc_2", "ds.pdf")

    assert len(chunks) > 1
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_index == i
        assert chunk.chunk_id == f"doc_2_p1_c{i}"
        assert chunk.page_number == 1
        assert len(chunk.text) <= 120  # Roughly conforms to chunk size + boundary splits


def test_page_isolation_prevents_cross_page_spillover():
    """Verify that chunks never blend text across page boundaries."""
    chunker = PageAwareChunker(chunk_size=500, chunk_overlap=50)
    pages = [
        ExtractedPage(page_number=1, text="Page 1 exclusive content.", char_count=25),
        ExtractedPage(page_number=2, text="Page 2 exclusive content.", char_count=25),
    ]
    chunks = chunker.chunk_pages(pages, "doc_3", "isolated.pdf")

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert "Page 1" in chunks[0].text
    assert "Page 2" not in chunks[0].text

    assert chunks[1].page_number == 2
    assert chunks[1].chunk_index == 1
    assert "Page 2" in chunks[1].text
    assert "Page 1" not in chunks[1].text


def test_chunking_skips_empty_pages_and_preserves_page_numbers():
    """Verify that empty pages generate zero chunks while subsequent pages retain correct numbers."""
    chunker = PageAwareChunker(chunk_size=500, chunk_overlap=50)
    pages = [
        ExtractedPage(page_number=1, text="Text on page one.", char_count=18),
        ExtractedPage(page_number=2, text="", char_count=0),  # Blank page
        ExtractedPage(page_number=3, text="Text on page three.", char_count=20),
    ]
    chunks = chunker.chunk_pages(pages, "doc_4", "gaps.pdf")

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == "Text on page one."

    # Page 3 must remain page 3 despite page 2 being empty
    assert chunks[1].page_number == 3
    assert chunks[1].chunk_index == 1
    assert chunks[1].text == "Text on page three."


# ==============================================================================
# Document Processing Service Tests
# ==============================================================================


import asyncio


def test_processing_service_end_to_end(tmp_path: Path):
    """Verify full extraction, chunking, and persistence workflow through DocumentProcessingService."""
    upload_dir = tmp_path / "uploads"
    metadata_file = tmp_path / "data" / "documents.json"
    chunks_dir = tmp_path / "data" / "chunks"

    doc_service = DocumentService(upload_dir=upload_dir, metadata_file=metadata_file)
    processing_service = DocumentProcessingService(
        document_service=doc_service,
        chunks_dir=chunks_dir,
        chunk_size=200,
        chunk_overlap=30,
    )

    # 1. Create and save a document via DocumentService
    pdf_file = create_sample_pdf(
        tmp_path / "temp_source.pdf",
        [
            "Chapter 1: Relational Databases and SQL Basics. Structured query language.",
            "Chapter 2: Normalization (1NF, 2NF, 3NF, BCNF) and Functional Dependencies.",
        ],
    )

    from fastapi import UploadFile
    with open(pdf_file, "rb") as f:
        up = UploadFile(file=f, filename="database_systems.pdf")
        meta = asyncio.run(doc_service.save_document(up))

    doc_id = meta.id

    # 2. Process document
    summary = processing_service.process_document(doc_id)

    assert summary.document_id == doc_id
    assert summary.document_name == "database_systems.pdf"
    assert summary.total_pages == 2
    assert summary.total_chunks >= 2
    assert summary.total_characters > 0

    # 3. Verify chunk persistence
    chunk_file = chunks_dir / f"{doc_id}.json"
    assert chunk_file.exists()

    persisted_chunks = processing_service.get_chunks(doc_id)
    assert len(persisted_chunks) == summary.total_chunks
    assert persisted_chunks[0].document_id == doc_id
    assert persisted_chunks[0].document_name == "database_systems.pdf"
    assert persisted_chunks[0].page_number in (1, 2)


def test_processing_service_unknown_document(tmp_path: Path):
    """Verify that processing an unknown document ID raises DocumentNotFoundError."""
    doc_service = DocumentService(
        upload_dir=tmp_path / "uploads",
        metadata_file=tmp_path / "data" / "documents.json",
    )
    processing_service = DocumentProcessingService(
        document_service=doc_service,
        chunks_dir=tmp_path / "data" / "chunks",
    )

    with pytest.raises(DocumentNotFoundError):
        processing_service.process_document("non_existent_uuid_12345")


def test_processing_failure_leaves_no_partial_chunks(tmp_path: Path):
    """Verify that if extraction fails (e.g. textless PDF), no chunk JSON is persisted."""
    upload_dir = tmp_path / "uploads"
    metadata_file = tmp_path / "data" / "documents.json"
    chunks_dir = tmp_path / "data" / "chunks"

    doc_service = DocumentService(upload_dir=upload_dir, metadata_file=metadata_file)
    processing_service = DocumentProcessingService(
        document_service=doc_service,
        chunks_dir=chunks_dir,
    )

    # Save a blank PDF
    blank_pdf = create_sample_pdf(tmp_path / "blank.pdf", ["", ""])
    from fastapi import UploadFile
    with open(blank_pdf, "rb") as f:
        up = UploadFile(file=f, filename="blank.pdf")
        meta = asyncio.run(doc_service.save_document(up))

    with pytest.raises(NoTextExtractedError):
        processing_service.process_document(meta.id)

    # Confirm no chunk file was created
    assert not (chunks_dir / f"{meta.id}.json").exists()
