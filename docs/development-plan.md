# CampusIQ Development Plan & Phased Roadmap

This document outlines the 10-phase roadmap for developing **CampusIQ**. Each phase has well-defined objectives, explicit deliverables, educational takeaways, and strict dependencies on preceding phases.

---

## 🗺️ Phase Dependency Graph

```mermaid
graph TD
    P1[Phase 1: Project Setup & Architecture Blueprint] --> P2[Phase 2: Environment Setup, Dependencies & Config]
    P2 --> P3[Phase 3: Document Processing & Ingestion Engine]
    P2 --> P4[Phase 4: Embeddings & ChromaDB Vector Store]
    P3 --> P4
    P4 --> P5[Phase 5: RAG Pipeline with LangChain & Google Gemini]
    P5 --> P6[Phase 6: FastAPI REST API & Endpoints]
    P6 --> P7[Phase 7: Backend Testing & API Validation]
    P1 --> P8[Phase 8: Frontend UI Foundation React + Vite + Tailwind]
    P6 --> P9[Phase 9: Full-Stack Integration: Uploads & Citation QA]
    P7 --> P9
    P8 --> P9
    P9 --> P10[Phase 10: Evaluation, Hardening & Project Finalization]
```

---

## 📋 Dependency Matrix

| Phase | Title | Immediate Prerequisites | Status | Rationale for Dependency |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Project Setup & Architecture Blueprint | None | **Completed** | Establishes foundational directory structure, `.gitignore`, and documentation. |
| **Phase 2** | Environment Setup, Dependencies & Config | Phase 1 | **Completed** | Virtual environment, requirements, and basic health-check foundation. |
| **Phase 3** | PDF Upload & Document Management | Phase 2 | **Completed** | Secure multipart PDF uploads, validation, JSON manifest, listing, and deletion. |
| **Phase 4** | PDF Text Extraction & Page-Aware Chunking | Phase 3 | **Completed** | Page-by-page text extraction (PyMuPDF) and recursive character chunking (LangChain) with atomic chunk persistence. |
| **Phase 5** | Embeddings & ChromaDB Vector Store | Phase 4 | **Completed** | Generates dense embeddings (`all-MiniLM-L6-v2`), persists chunks in persistent ChromaDB, and coordinates vector deletion. |
| **Phase 6** | Semantic Search & Retrieval | Phase 5 | **Completed** | Nearest-neighbor vector similarity queries, rank preservation, geometric similarity derivation, and `POST /api/search`. |
| **Phase 7** | Grounded AI Answer Generation with Google Gemini | Phase 6 | **Completed** | Prompt engineering with prompt-injection defense, official `google-genai` SDK integration, citation validation, and `POST /api/ask`. |
| **Phase 8** | Frontend UI Foundation (React/Vite/Tailwind) | Phase 1 | Upcoming | Client-side component system, layout, and document management UI. |
| **Phase 9** | Full-Stack Integration | Phase 7, Phase 8 | Upcoming | Connects React UI with FastAPI endpoints for upload progress and citation-grounded chat. |
| **Phase 10** | Evaluation, Hardening & Documentation | Phase 9 | Upcoming | Retrieval benchmarking, hallucination suppression review, and production hardening. |

---

## 🔍 Detailed Phase Descriptions

### Phase 1: Project Setup, Structure & Architecture Blueprint *(Completed)*
- **Goal**: Create clean workspace layout, documentation, and version control guardrails.
- **Deliverables**: Root and modular directories, `.gitignore`, `architecture.md`, `development-plan.md`, `README.md`.

---

### Phase 2: Python Backend Environment, Dependencies & Configuration *(Completed)*
- **Goal**: Set up isolated Python environment, define dependency contracts, and implement health-check foundation.
- **Deliverables**: `.venv`, `requirements.txt`, `.env.example`, `config.py`, `app/main.py`, `app/api/health.py`, `test_health.py`.

---

### Phase 3: PDF Upload and Document Management *(Completed)*
- **Goal**: Implement secure PDF upload, streaming size validation, atomic JSON manifest persistence, document listing, and safe deletion.
- **Deliverables**: `app/api/documents.py`, `app/services/document_service.py`, `app/schemas/document.py`, `test_documents.py`.

---

### Phase 4: PDF Text Extraction and Page-Aware Chunking *(Completed)*
- **Goal**: Page-by-page text extraction and recursive chunking preserving document and page metadata, with atomic chunk persistence.
- **Deliverables**:
  - `backend/app/rag/extractor.py`: PyMuPDF text extractor capturing 1-based page numbers and detecting encryption.
  - `backend/app/rag/splitter.py`: LangChain `RecursiveCharacterTextSplitter` chunking pages independently to avoid cross-page citation ambiguity.
  - `backend/app/services/document_processing_service.py`: Orchestrates extraction, chunking, and atomic JSON persistence at `data/chunks/{document_id}.json`.
  - `POST /api/documents/{document_id}/process`: FastAPI endpoint returning processing summary.
  - `test_extraction_chunking.py` & API integration tests in `test_documents.py`.

---

### Phase 5: Embeddings & ChromaDB Vector Store Integration *(Completed)*
- **Prerequisites**: Phase 4
- **Goal**: Implement dense semantic embedding generation (`sentence-transformers/all-MiniLM-L6-v2`) and local persistent ChromaDB indexing.
- **Deliverables**:
  - `backend/app/rag/embeddings.py`: Sentence-Transformers wrapper for `all-MiniLM-L6-v2` with batching, finite validation, and deterministic `FakeEmbeddingService`.
  - `backend/app/rag/vectorstore.py`: ChromaDB manager handling collection lifecycle, cosine distance (`{"hnsw:space": "cosine"}`), and deterministic-ID upserting.
  - `backend/app/schemas/indexing.py`: `IndexingSummary` Pydantic response schema.
  - `backend/app/services/document_indexing_service.py`: Orchestrator for chunk loading, embedding generation, ChromaDB persistence, and stale ID pruning.
  - `POST /api/documents/{document_id}/index`: Dedicated endpoint returning indexing statistics.
  - Integrated ChromaDB vector cleanup in `DocumentService.delete_document()`.
  - Automated tests: `test_embeddings.py`, `test_vectorstore.py`, `test_indexing.py`, `test_real_model_smoke.py`, and updated `test_documents.py`.
- **Engineering Concept**: Dense embeddings, vector databases, idempotent indexing, and multi-engine cleanup failure handling.

---

### Phase 6: Semantic Search and Retrieval (Completed)
- **Prerequisites**: Phase 5
- **Goal**: Implement semantic retrieval pipeline over indexed ChromaDB vector store.
- **Deliverables**:
  - `backend/app/rag/vectorstore.py`: Implemented `query_vectors()` nearest-neighbor search method using cosine distance (`{"hnsw:space": "cosine"}`), safe empty-collection handling, and document-scoped filtering.
  - `backend/app/schemas/retrieval.py`: Pydantic request and response schemas (`SearchRequest`, `SearchResultItem`, `SearchResponse`) with strict input validation and source provenance tracking.
  - `backend/app/services/retrieval_service.py`: `RetrievalService` orchestrating query vectorization, document existence verification, vector store search, rank preservation, and geometric similarity score calculation ($s = \max(0.0, \min(1.0, 1.0 - d))$).
  - `backend/app/api/search.py`: Dedicated endpoint `POST /api/search` with standardized HTTP error mappings (404, 422, 500, 503) and diagnostic path sanitization.
  - `backend/app/main.py`: Mounted search router under `/api`.
  - Automated tests: `test_retrieval_service.py` (12 tests), `test_search_api.py` (11 tests), and expanded `test_vectorstore.py` (23 tests).
- **Engineering Concept**: Vector similarity search, cosine distance metrics, geometric similarity score derivation, provenance retention, and clean error sanitization.
- **Scope Boundary**: Retrieves relevant document passages and metadata only. Grounded LLM answer generation using Google Gemini is reserved for Phase 7.

---

### Phase 7: Grounded AI Answer Generation with Google Gemini (Completed)
- **Prerequisites**: Phase 6
- **Goal**: Implement grounded academic answer generation with citation validation using Google Gemini.
- **Deliverables**:
  - Official SDK Integration: Installed `google-genai>=2.33.0,<3.0.0` with dynamic environment settings evaluation, timeout clamping, and token limiting.
  - `backend/app/schemas/answer.py`: Pydantic v2 schemas (`AskRequest`, `CitationItem`, `AskResponse`) with strict question length, top_k bounds $[1, 10]$, boolean rejection, and excerpt truncation.
  - `backend/app/rag/prompts.py`: Citation-focused prompt templates with untrusted evidence framing (`[S1]`, `[S2]`), explicit prompt-injection defense, and strict insufficient-evidence instructions.
  - `backend/app/rag/citations.py`: Regex extraction, validation against evidence mappings, resolution to trusted vector store metadata, deduplication, and safe sanitization of unsupported tags.
  - `backend/app/services/answer_generation_service.py`: `AnswerGenerationService` orchestrating retrieval, 0-evidence early short-circuiting, Gemini API generation, citation validation, and error classification.
  - `backend/app/api/ask.py`: FastAPI endpoint `POST /api/ask` with standardized HTTP error mappings (404, 422, 429, 502, 503, 504, 500) and credential sanitization.
  - Automated tests: 74 Phase 7 tests covering prompts, citations, services, API error mappings, and end-to-end RAG lifecycle integration (`test_prompts_and_citations.py`, `test_answer_generation_service.py`, `test_ask_api.py`, `test_phase7_e2e_integration.py`). Total offline suite: 185 tests.
- **Engineering Concept**: Retrieval-augmented prompt engineering, prompt injection defense, untrusted reference framing, LLM error taxonomy, and deterministic citation verification.

---

### Phase 8: Frontend UI Foundation (React, Vite & Tailwind CSS)
- **Prerequisites**: Phase 1
- **Goal**: Build the client application skeleton with a modern, responsive design system.
- **Deliverables**:
  - React application initialized with Vite in `frontend/`.
  - Tailwind CSS configured with a curated educational/academic color palette.
  - Core component library:
    - Navbar & Document Sidebar
    - Drag-and-drop File Upload component with upload progress indication
    - Chat message stream with markdown formatting
    - Citation badge and source context viewer drawer
- **Engineering Concept**: Component-driven UI development, modern CSS design tokens, and accessible interactive states.

---

### Phase 9: Full-Stack Integration
- **Prerequisites**: Phase 7, Phase 8
- **Goal**: Connect React frontend to FastAPI backend, enabling real-time academic Q&A with live citations.
- **Deliverables**:
  - API client service in frontend (`axios` / `fetch`) with error interceptors.
  - Live document upload and ingestion flow with real-time feedback.
  - Interactive chat interface displaying streaming or rendered responses with interactive citation chips (clicking a citation opens the referenced page/snippet).
  - Cross-Origin Resource Sharing (CORS) validation.
- **Engineering Concept**: End-to-end client-server synchronization, optimistic UI updates, and citation interactivity.

---

### Phase 10: Evaluation, Hardening & Project Finalization
- **Prerequisites**: Phase 9
- **Goal**: Benchmark retrieval quality, harden application against security vulnerabilities, and prepare final documentation.
- **Deliverables**:
  - RAG grounding evaluation (hallucination checks, retrieval recall assessment).
  - Rate limiting, file size limits, and sanitization review.
  - Polished documentation, API guides, and execution demo scripts.
  - Project showcase readiness.
- **Engineering Concept**: Production readiness, performance profiling, and AI application governance.
