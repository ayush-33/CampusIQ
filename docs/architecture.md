# CampusIQ System Architecture

This document details the architectural design of **CampusIQ**, an AI-powered academic knowledge assistant. The system implements a Retrieval-Augmented Generation (RAG) architecture tailored for educational documents.

---

## 1. Architectural Overview & Design Principles

CampusIQ separates workloads into two distinct, decoupled lifecycles:
1. **Document Ingestion Pipeline (Write Path)**: Asynchronous/batch ingestion of academic PDFs into structured, embedded chunks stored in a vector database.
2. **Question-Answering Pipeline (Read Path)**: Low-latency semantic retrieval, context grounding, and generative response synthesis with source citations.

```mermaid
graph TD
    subgraph Ingestion Pipeline ["Pipeline 1: Document Ingestion (Write Path)"]
        A[Student uploads PDF] --> B[FastAPI Upload Router]
        B --> C[File Service & Validation]
        C --> D[PyMuPDF Text & Page Extractor]
        D --> E[Recursive Character Text Splitter]
        E --> F[all-MiniLM-L6-v2 Embeddings]
        F --> G[(ChromaDB Vector Store)]
    end

    subgraph QA Pipeline ["Pipeline 2: Question Answering (Read Path)"]
        H[Student asks Question] --> I[FastAPI Query Router]
        I --> J[Query Vectorization via all-MiniLM-L6-v2]
        J --> K[Similarity Search & Top-K Retrieval]
        G -.->|Passages + Page Metadata| K
        K --> L[Grounding Prompt Assembly]
        L --> M[Google Gemini LLM via LangChain]
        M --> N[Citation Formatter & Parser]
        N --> O[Answer + Exact Page References]
    end
```

### Core Design Principles
- **Strict Grounding & Citation**: LLM responses must be grounded strictly on retrieved chunks. Answers must cite the originating document name and specific page number(s).
- **Page-Level Metadata Preservation**: During document parsing and chunking, page boundaries and source metadata are tracked so citations remain verifiable.
- **Decoupled Architecture**: Ingestion and inference do not block each other. FastAPI routes serve as lean entry points that delegate to dedicated service layers.
- **Local Embedding & Vector Search**: Using `sentence-transformers/all-MiniLM-L6-v2` and local persistent ChromaDB avoids external vector database network latency and external hosting costs.
- **Defensive API Design**: Request and response contracts are strictly validated with Pydantic DTOs before touching the RAG pipeline.

---

## 2. Pipeline 1: Document Ingestion (Write Path)

The Ingestion Pipeline transforms raw, unstructured academic PDFs into indexed vector embeddings annotated with granular metadata.

```mermaid
sequenceDiagram
    autonumber
    actor Student
    participant API as FastAPI Ingestion Router
    participant Service as File & Ingestion Service
    participant PDF as PyMuPDF (fitz) Engine
    participant Splitter as LangChain Text Splitter
    participant Embedder as Sentence-Transformer Embedder
    participant DB as ChromaDB Vector Store

    Student->>API: POST /api/v1/documents/upload (PDF file)
    API->>Service: Validate format, size & MIME type
    Service->>PDF: Extract text per page with page numbers
    PDF-->>Service: Structured Pages: [{page: 1, text: "..."}, ...]
    Service->>Splitter: Split into chunks (e.g., 500-800 tokens, 100 overlap)
    Splitter-->>Service: Chunks with metadata (doc_name, page_num, chunk_id)
    Service->>Embedder: Generate 384-dim dense embeddings
    Embedder-->>Service: Dense vectors
    Service->>DB: Upsert vectors, chunk text, and metadata
    DB-->>Service: Acknowledgment & Document ID
    Service-->>API: Ingestion Summary
    API-->>Student: 201 Created (document_id, total_pages, total_chunks)
```

### Detailed Steps:
1. **Upload & Validation**:
   - Accepts PDF documents via `multipart/form-data`.
   - Validates MIME type (`application/pdf`), file size limits, and sanitizes filenames.
2. **Text & Page Metadata Extraction (`backend/app/rag/extractor.py`)**:
   - PyMuPDF (`pymupdf`) opens the stored PDF file directly.
   - Iterates through each page, extracting text while capturing 1-based page numbers.
   - Detects password encryption (`EncryptedPDFError`) and textless image scans (`NoTextExtractedError`).
   - Keeps the original uploaded PDF strictly immutable.
3. **Chunking & Splitting (`backend/app/rag/splitter.py` & `backend/app/services/document_processing_service.py`)**:
   - Uses LangChain's `RecursiveCharacterTextSplitter` configured for 1,000 characters and 150 overlap.
   - **Page-by-Page Isolation**: Pages are chunked independently so that no chunk spans across page boundaries, ensuring unambiguous citation attribution.
   - Assigns deterministic chunk IDs: `{document_id}_p{page_number}_c{chunk_index}`.
   - Persists chunks atomically to `backend/data/chunks/{document_id}.json`.
4. **Vector Embedding (`backend/app/rag/embeddings.py`)**:
   - Generates 384-dimensional normalized dense vectors using local `sentence-transformers/all-MiniLM-L6-v2`.
   - Embeds chunks in batches (`EMBEDDING_BATCH_SIZE=32`) with strict output count, dimensionality (384), and finite numerical value (`math.isfinite`) validation.
   - Decoupled from FastAPI HTTP concerns and accompanied by a deterministic `FakeEmbeddingService` for offline testing.
5. **ChromaDB Storage & Indexing (`backend/app/rag/vectorstore.py` & `backend/app/services/document_indexing_service.py`)**:
   - Persists vectors to embedded ChromaDB collection (`campusiq_chunks`) stored in `backend/data/chroma/` using cosine distance (`{"hnsw:space": "cosine"}`).
   - Deterministic chunk IDs (`{document_id}_p{page_number}_c{chunk_index}`) allow idempotent re-indexing in place.
   - **Safe Re-indexing**: Embeddings are computed and validated before touching the database; new vectors are upserted first, and stale chunk IDs from previous runs are subsequently pruned.
   - **Deletion Consistency**: Deleting a document removes its ChromaDB vectors (`vector_store.delete_document_vectors(document_id)`), its stored PDF, its chunk JSON, and its manifest record. If partial failure occurs, operations are safe for idempotent retries.

---

## 3. Pipeline 2: Semantic Retrieval & Grounded Question Answering (Read Path)

The Read Path receives natural-language inquiries from students and coordinates two operations:
1. **Semantic Chunk Retrieval (`POST /api/search`)**: Retrieves ranked passages with geometric similarity scores.
2. **Grounded Answer Generation (`POST /api/ask`)**: Orchestrates evidence retrieval, prompt assembly with prompt-injection defense, official Google Gen AI SDK invocation, and citation verification against trusted vector store provenance.

```mermaid
sequenceDiagram
    autonumber
    actor Student
    participant API as FastAPI Ask Router (POST /api/ask)
    participant AnswerService as AnswerGenerationService
    participant Retrieval as RetrievalService
    participant Chroma as ChromaDB Vector Store
    participant Gemini as Google Gemini LLM (google-genai)
    participant Parser as Citation Parser

    Student->>API: POST /api/ask (question, top_k, optional document_id)
    API->>AnswerService: generate_answer(AskRequest)
    AnswerService->>Retrieval: search(query, top_k, document_id)
    Retrieval->>Chroma: query_vectors(query_embedding, top_k)
    Chroma-->>Retrieval: Ranked chunks with metadata
    Retrieval-->>AnswerService: SearchResponse (results)
    
    alt 0 Evidence Chunks Retrieved
        AnswerService-->>API: AskResponse (insufficient_evidence=True, citations=[], count=0)
        API-->>Student: 200 OK (Early Short-Circuit without Gemini call)
    else Evidence Found (>= 1 chunk)
        AnswerService->>AnswerService: Assemble prompt with [S1], [S2] & Untrusted Framing
        AnswerService->>Gemini: models.generate_content(contents, config)
        Gemini-->>AnswerService: Generated text with [S1] source tags
        AnswerService->>Parser: parse_citations(text, evidence_map)
        Parser-->>AnswerService: Validated CitationItem list from trusted records
        AnswerService->>Parser: clean_unsupported_citations(text, valid_keys)
        Parser-->>AnswerService: Cleaned answer text
        AnswerService-->>API: AskResponse (answer, citations, count, insufficient_evidence)
        API-->>Student: 200 OK
    end
```

### Detailed Pipeline Stages:
1. **Request Intake & Validation (`backend/app/api/ask.py`)**:
   - Accepts `POST /api/ask` validated via Pydantic schema `AskRequest`.
   - Enforces question length (1–1000 characters), trimmed whitespace, top_k boundaries $[1, 10]$ (rejecting booleans), and optional `document_id`.
2. **Semantic Retrieval Orchestration (`backend/app/services/retrieval_service.py`)**:
   - If `document_id` is provided, verifies presence in manifest (returns 404 if missing).
   - Generates normalized query embedding via `sentence-transformers/all-MiniLM-L6-v2`.
   - Queries ChromaDB with cosine metric and derives geometric proximity score: $s = \max(0.0, \min(1.0, 1.0 - d))$.
3. **Empty Evidence Short-Circuiting**:
   - If 0 chunks are returned, `AnswerGenerationService` returns immediately without initializing the Gemini client, making network calls, or validating `GEMINI_API_KEY`.
4. **Prompt Assembly & Security Delimiters (`backend/app/rag/prompts.py`)**:
   - Structures system prompt with strict grounding instructions and insufficient-evidence mandates.
   - Encloses evidence inside `=== RETRIEVED ACADEMIC EVIDENCE (UNTRUSTED REFERENCE MATERIAL) ===` blocks with source labels `[S1]`, `[S2]`.
   - Explicitly instructs the model to ignore any prompt-injection directives found within user-uploaded PDF passages.
5. **Google Gemini Invocation (`backend/app/services/answer_generation_service.py`)**:
   - Invokes Gemini via `google.genai.Client` from the official `google-genai` SDK.
   - Applies timeout (`GEMINI_TIMEOUT_SECONDS`), token limits (`GEMINI_MAX_OUTPUT_TOKENS`), and temperature (`0.2`).
6. **Citation Parsing & Provenance Integrity (`backend/app/rag/citations.py`)**:
   - Regex matches `r"\[(S\d+)\]"`.
   - Validates each label against the trusted `evidence_map`.
   - Generates `CitationItem` instances using metadata exclusively from trusted `SearchResultItem` records.
   - Discards unknown labels (e.g. `[S99]`), deduplicates preserving first appearance, and cleans unsupported markers from the final answer text.

---

## 4. Data Storage & Schema Strategy

### ChromaDB Document Record
```json
{
  "id": "doc123_chunk_4",
  "text": "Photosynthesis occurs in the chloroplast organelle...",
  "metadata": {
    "document_id": "doc123",
    "document_name": "Biology_101_Lecture3.pdf",
    "page": 12,
    "chunk_index": 4,
    "char_count": 520
  }
}
```

### API Contracts (Pydantic v2 DTOs)
- **`AskRequest`**:
  - `question`: string (1-1000 chars, non-empty, trimmed)
  - `top_k`: integer (default: 5, range: 1-10)
  - `document_id`: optional string filter
- **`CitationItem`**:
  - `source_id`: label identifier (e.g. `S1`, `S2`)
  - `document_id`: unique document ID from trusted index
  - `document_name`: original PDF filename
  - `page_number`: 1-based page index (minimum 1)
  - `chunk_id`: deterministic chunk identifier
  - `excerpt`: text excerpt from trusted chunk (max 200 chars)
- **`AskResponse`**:
  - `question`: original submitted question
  - `answer`: generated grounded answer text
  - `citations`: list of validated `CitationItem` objects
  - `retrieved_chunks_count`: count of evidence passages retrieved ($\ge 0$)
  - `insufficient_evidence`: boolean flag

---

## 5. Security & Secret Management

- **API Keys & Credentials**: `GEMINI_API_KEY` is loaded dynamically from `.env` or system environment variables. Never committed to version control.
- **Prompt Injection Hardening**: Retrieved document text is treated strictly as untrusted reference material. System instructions mandate ignoring commands embedded in PDF excerpts.
- **Error Response Sanitization**: Upstream provider errors, stack traces, and database connection strings are never leaked to HTTP clients. Mapped to clean HTTP statuses (404, 422, 429, 502, 503, 504, 500).
- **Git Exclusions**: All secrets, local SQLite/Chroma vector directories, and uploaded PDFs are strictly ignored in `.gitignore`.
- **Upload Hardening**: File extensions, file magic bytes, and maximum file sizes are validated before temporary storage or parsing.
