# VidyaAI (CampusIQ) — Comprehensive Technical Architecture & Implementation Audit Report

**Audit Date:** 2026-11-26  
**Audit Scope:** Read-only static & offline-test audit of `c:\Users\Ayush\Desktop\CampusIQ`  
**Repository Git State (`CampusIQ/`):** Branch `test` (tracking `origin/test`), latest commit `0b4da6d` (`Conversational fix`), **8 unstaged modified files** (`backend/.env.example`, `backend/app/api/ask.py`, `backend/app/core/config.py`, `backend/app/services/answer_generation_service.py`, `backend/tests/test_answer_generation_service.py`, `backend/tests/test_ask_api.py`, `backend/tests/test_conversation_rag.py`, `frontend/src/components/qa/QuestionWorkspace.tsx`).  
*(Note: The outer folder `c:\Users\Ayush\Desktop\CampusIQ` is not a git repository; `.git` resides inside `CampusIQ/`.)*

---

## 1. Executive Summary

**VidyaAI** (internally named `CampusIQ` in several configuration defaults, package metadata, and prompt headers) is a full-stack academic Retrieval-Augmented Generation (RAG) application built with a **React + TypeScript + Vite + Tailwind CSS** frontend and a **Python 3.12 + FastAPI + SQLAlchemy 2.x + PostgreSQL + ChromaDB + Google Gemini (`google-genai`)** backend.

### Feature Implementation Classification

| Feature Area | Status | Verification Evidence |
|---|---|---|
| **Digital PDF Upload, Validation & Deduplication** | **Fully implemented and verified through code** (with 1 latent logging bug) | SHA-256 streaming validation, `%PDF-` magic header check, 10 MiB cap, dual persistence in `documents.json` and PostgreSQL `documents`; `logger` missing in [documents.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/documents.py#L78). |
| **Page-Aware Text Extraction & Chunking** | **Fully implemented and verified through code** | PyMuPDF (`pymupdf`) per-page extraction ([extractor.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/extractor.py#L38-L99)) + LangChain `RecursiveCharacterTextSplitter` (`1000` chars / `150` overlap) isolated per page ([splitter.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/splitter.py#L14-L81)). |
| **Local Dense Embeddings & ChromaDB Indexing** | **Fully implemented and verified through code** | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, normalized) + persistent ChromaDB cosine HNSW store with deterministic IDs & stale-vector pruning ([embeddings.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/embeddings.py#L74-L169), [vectorstore.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/vectorstore.py#L36-L376)). |
| **Single, Multi-Document & Collection Retrieval** | **Fully implemented and verified through code** | Balanced per-document quota + global relevance fallback pool + `RETRIEVAL_MIN_SIMILARITY` filtering ([retrieval_service.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/retrieval_service.py#L59-L251)). |
| **Conversational RAG, History & Query Rewriting** | **Fully implemented and verified through code** | Chronological history retrieval (`CONVERSATION_HISTORY_LIMIT=6`), Gemini query rewriting ([query_rewriter_service.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/query_rewriter_service.py#L24-L173)), greeting fast path ([conversational_service.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/conversational_service.py#L104-L160)). |
| **Three Answer Modes & Grounded Citations** | **Implemented, prompt-enforced (not post-verified)** | `strict_document`, `document_plus_explanation`, `general_tutor` ([prompts.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/prompts.py#L19-L290)); citation metadata resolved strictly from retrieved chunks ([citations.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/citations.py#L55-L175)). |
| **Conversation Lifecycle & Atomic Turn Persistence** | **Implemented and verified via mocked/SQLite tests** (with UI count-drift bug) | Row-level `with_for_update()` locking + atomic single-commit turn persistence ([conversation_service.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/conversation_service.py#L736-L906)); frontend `document_count` drifts on idempotent re-attach ([ConversationContext.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/context/ConversationContext.tsx#L478-L489)). |
| **Gemini Reliability (Retries, Budget, Fallback)** | **Implemented in WIP working tree, verified via offline mocks** | Uncommitted in `backend/app/services/answer_generation_service.py`, `api/ask.py`, `core/config.py`; bounded retries, `Retry-After` parsing, 45s total budget, opt-in fallback (`false` by default). |
| **Background Job Tracking (`TaskJobModel`)** | **Present but unused** | Model & Alembic table `jobs` exist ([job.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/models/job.py#L34-L103)); zero callers; processing/indexing remain synchronous. |
| **Handwriting OCR Pipeline** | **Missing from app; experimental R&D only** | Zero OCR endpoints/services in `CampusIQ/backend` or `frontend`. Isolated experiments live in `c:\Users\Ayush\Desktop\CampusIQ\ocr_benchmark\` where Stage 3 TrOCR failed production accuracy targets (89.19% strict CER). |
| **Authentication / Authorization** | **Missing** | Single-tenant local app; no auth middleware, user model, or session tokens. |
| **Frontend Test Suite** | **Potentially defective (1 failing test)** | `QuestionWorkspaceConversation.test.tsx` fails 1 test (`110 passed, 1 failed`) because `QuestionWorkspace` does not render `activeConversation.title`. |

---

## 2. Actual Project Directory Structure

```text
c:\Users\Ayush\Desktop\CampusIQ\
├── vidyaai_pre_cleanup_backup.dump             # PostgreSQL database backup dump
├── ocr_benchmark/                              # Standalone experimental OCR R&D suite (NOT wired into app)
│   ├── stage1_preprocessing.py                 # Active-sheet isolation, skew, line suppression, Sauvola
│   ├── stage2_segmentation.py                  # 12-strip projection, RANSAC baseline, DP seam carving
│   ├── stage3_recognition.py                   # Offline TrOCR-small-handwritten inference
│   ├── benchmark_runner.py                     # PP-OCRv5 mobile vs server ONNX benchmark
│   ├── rag_evaluator.py                        # Synthetic font OCR-to-RAG evaluation
│   ├── models/                                 # Local ONNX & TrOCR model weights
│   ├── real_handwriting_dataset/               # 7 real student handwritten pages + ground truth
│   └── results/, samples/, stage*_previews/    # Benchmark outputs and reports
└── CampusIQ/                                   # Git repository root (branch: test)
    ├── .gitignore
    ├── README.md
    ├── docs/
    │   ├── architecture.md                     # Legacy Phase 1-7 architecture documentation
    │   ├── development-plan.md                 # Development roadmap
    │   └── technical-audit-report.md           # This technical audit report
    ├── backend/
    │   ├── .env                                # Local runtime environment secrets (present, untracked)
    │   ├── .env.example                        # Environment variable template (modified in WIP)
    │   ├── alembic.ini                         # Alembic configuration (URL injected dynamically)
    │   ├── pytest.ini                          # Excludes @pytest.mark.real_model by default
    │   ├── requirements.txt                    # Python dependencies
    │   ├── alembic/
    │   │   ├── env.py                          # Loads settings.DATABASE_URL & Base.metadata
    │   │   └── versions/
    │   │       ├── 756d7a9e0018_create_initial_schema.py
    │   │       └── 10924bff2ec1_add_sha256_hash_to_documents.py  # Current HEAD
    │   ├── app/
    │   │   ├── main.py                         # FastAPI app factory, CORS, lifespan sync, routers
    │   │   ├── api/                            # HTTP route controllers (health, documents, conversations, search, ask)
    │   │   ├── core/config.py                  # Env-loaded Settings singleton
    │   │   ├── db/database.py                  # SQLAlchemy engine, SessionLocal, Base, get_db
    │   │   ├── models/                         # 6 SQLAlchemy 2.0 ORM models
    │   │   ├── rag/                            # Extractor, splitter, embeddings, vectorstore, prompts, citations
    │   │   ├── schemas/                        # Pydantic v2 DTOs
    │   │   └── services/                       # Business logic & orchestration (9 service modules)
    │   ├── data/
    │   │   ├── documents.json                  # Legacy/active JSON document manifest
    │   │   ├── chunks/                         # Per-document chunk JSON files (6 files)
    │   │   └── chroma/                         # Active ChromaDB persistence (chroma.sqlite3 + segment dir)
    │   ├── chroma_db/chroma.sqlite3            # Unused/legacy ChromaDB artifact (188 KB)
    │   ├── uploads/                            # Stored raw PDF files named {doc_id}.pdf (9 files)
    │   └── tests/                              # 26 Pytest test files + conftest.py
    └── frontend/
        ├── index.html                          # HTML shell loading Google Fonts (Inter, Outfit)
        ├── package.json                        # Vite + React 19 + TS 6 + Tailwind 4 + Vitest
        ├── vite.config.ts                      # Dev proxy (/api -> 127.0.0.1:8000) & Vitest config
        └── src/
            ├── main.tsx                        # React 19 createRoot entry point
            ├── App.tsx                         # Root composition with ConversationProvider + AppShell
            ├── index.css                       # Tailwind v4 import & CSS design tokens
            ├── context/ConversationContext.tsx # Global study session state & turn orchestration
            ├── services/                       # Native fetch API wrapper + typed endpoint clients
            ├── types/                          # TypeScript interfaces mirrored from Pydantic schemas
            ├── lib/                            # cn() utility and byte/date formatters
            └── components/                     # layout/, documents/, conversations/, qa/, common/
```

### Key Entry Points & Initialization
- **Backend Entry:** [main.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/main.py#L27-L64) defines `lifespan` (running `sync_documents_manifest_to_db()` outside test runs), instantiates `FastAPI`, registers `CORSMiddleware`, and mounts 5 routers under `settings.API_V1_PREFIX` (`/api`).
- **Database Entry:** [database.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/db/database.py#L31-L60) lazily constructs the SQLAlchemy `engine`, `SessionLocal`, `Base`, and `get_db()`.
- **Service Providers:** Services use module-level lazy singletons (`default_*_service`) exposed via FastAPI `Depends(get_*_service)` functions (or stateless instantiation in `get_conversation_service()`).
- **Frontend Entry:** [main.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/main.tsx#L1-L10) mounts `<App />` inside `<StrictMode>`. [App.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/App.tsx#L8-L18) wraps `<AppShell>` inside `<ConversationProvider>`.

---

## 3. Verified Technology Stack

| Layer | Expected | Actual Verified Implementation & Version | Status / Discrepancy |
|---|---|---|---|
| **Frontend Core** | React, TypeScript, Vite | `react` `^19.3.1`, `react-dom` `^19.3.1`, `typescript` `~6.0.3`, `vite` `^8.3.4` ([package.json](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/package.json#L13-L35)) | Verified |
| **Frontend Styling** | Tailwind CSS | `tailwindcss` `^4.3.3`, `@tailwindcss/vite` `^4.3.3`, `clsx` `^2.1.1`, `tailwind-merge` `^3.7.0`, `lucide-react` `^1.61.0` | Verified |
| **HTTP Client** | Axios | **Not installed / not used.** Uses native `fetch` in [apiClient.ts](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/services/apiClient.ts#L102-L158) | **Discrepancy (no Axios)** |
| **Routing / State** | React Router, Hooks, Context API | React Hooks + `ConversationContext`. **No React Router**; tab switching via `useState` in [AppShell.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/layout/AppShell.tsx#L17) | **Discrepancy (no Router)** |
| **Backend Core** | Python 3.12, FastAPI, Pydantic, Uvicorn | Python `3.12.10`, `fastapi` `0.162.0`, `pydantic` `2.14.2`, `uvicorn` `0.54.0` | Verified |
| **ORM & DB** | SQLAlchemy 2.x, Alembic, PostgreSQL (`vidyaai`) | `sqlalchemy` `2.1.8`, `alembic` `1.20.1`, `psycopg` `3.3.8`; `.env` defines `DATABASE_URL` | Verified |
| **PDF & Splitting** | PyMuPDF, LangChain Text Splitters | `pymupdf` `2.1`, `langchain-text-splitters` `1.1.3` | Verified |
| **Embeddings & Vector DB** | Sentence Transformers (`all-MiniLM-L6-v2`, 384d), ChromaDB | `sentence-transformers` `6.2.0` (`sentence-transformers/all-MiniLM-L6-v2`, dim `384`), `chromadb` `1.5.9` | Verified |
| **LLM SDK** | Google Gemini (`google-genai`) | `google-genai` `2.34.0` (default model `gemini-3.5-flash-lite` in `config.py:84`) | Verified |
| **Testing** | Pytest, Vitest | `pytest` `9.2.0`, `httpx` `0.28.1`; `vitest` `^5.0.5`, `@testing-library/react` `^16.3.3`, `jsdom` `^29.1.1`, `oxlint` `^1.88.0` | Verified |

---

## 4. High-Level System Architecture

VidyaAI separates **document ingestion** (upload, text extraction, chunking, embedding, indexing) from **conversational RAG Q&A** (session scoping, history loading, query rewriting, vector retrieval, grounded Gemini generation, citation validation, and atomic DB persistence).

```mermaid
flowchart LR
    User["Student (Browser)"] --> ReactUI["React 19 SPA (Vite + Tailwind)"]
    ReactUI -->|"fetch /api/* (Vite Proxy :5173 -> :8000)"| FastAPI["FastAPI Backend (:8000)"]

    subgraph BackendServices["FastAPI API & Service Layer"]
        DocAPI["/api/documents -> DocumentService / Processing / Indexing"]
        ConvAPI["/api/conversations -> ConversationService"]
        SearchAPI["/api/search -> RetrievalService"]
        AskAPI["/api/ask -> Conversational / AnswerGeneration / QueryRewriter"]
    end

    FastAPI --> DocAPI
    FastAPI --> ConvAPI
    FastAPI --> SearchAPI
    FastAPI --> AskAPI

    DocAPI -->|"Raw PDFs"| Uploads["uploads/{id}.pdf"]
    DocAPI -->|"Manifest"| Manifest["data/documents.json"]
    DocAPI -->|"Chunk JSON"| Chunks["data/chunks/{id}.json"]
    DocAPI -->|"Upsert/Delete Vectors"| Chroma[("ChromaDB (data/chroma)")]
    DocAPI -->|"Metadata & Status"| PG[("PostgreSQL (vidyaai)")]

    ConvAPI -->|"CRUD & History"| PG
    SearchAPI -->|"Query Vectors"| Chroma
    SearchAPI -->|"Check Doc Manifest"| Manifest
    AskAPI -->|"History & Turn Persistence"| PG
    AskAPI -->|"Rewrite & Generate"| Gemini["Google Gemini API (google-genai)"]
    AskAPI -->|"Retrieval"| SearchAPI
```

---

## 5. Frontend Architecture

### B1. Application Initialization & Layout
- [main.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/main.tsx#L6-L10) renders `<StrictMode><App /></StrictMode>` into `#root`.
- [App.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/App.tsx#L8-L18) wraps `<AppShell>` in `<ConversationProvider>`, passing three slot props:
  - `conversationSidebar={<ConversationSidebar />}`
  - `documentWorkspace={<DocumentLibrary />}`
  - `questionWorkspace={<QuestionWorkspace />}`
- **Routing:** There is **no React Router**. [AppShell.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/layout/AppShell.tsx#L17-L115) manages `activeTab` (`'ask' | 'documents' | 'sessions'`, defaulting to `'ask'`) and `isMobileMenuOpen`:
  - **Desktop (`>= 768px`):** Two-column layout. Left sidebar (`w-64`..`w-80`) toggles between `<DocumentLibrary />` (when `activeTab === 'documents'`) and `<ConversationSidebar />` (when `activeTab === 'ask' | 'sessions'`). Right main pane always shows `<QuestionWorkspace />`.
  - **Mobile (`< 768px`):** Single-pane view switching between `Sessions`, `Chat`, and `Documents` tabs, plus a slide-over `<MobileNavigation />` drawer.
- **Authentication:** None implemented.

### B2. Component Architecture & Communication

| Component | File | Responsibility | Communication / Props |
|---|---|---|---|
| `AppShell`, `AppHeader`, `MobileNavigation` | [AppShell.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/layout/AppShell.tsx) | Responsive shell, tab navigation, mobile drawer | Props `activeTab`, `onTabChange` |
| `ConversationSidebar` | [ConversationSidebar.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/conversations/ConversationSidebar.tsx) | Session list, client-side title filter (when `>3` sessions), inline rename, "New Study Session" (resets `activeConversationId` to `null` without DB call), pagination, delete modal | Consumes `useConversation()` |
| `ConversationDocumentModal` | [ConversationDocumentModal.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/conversations/ConversationDocumentModal.tsx) | Lists library PDFs via `listDocuments()`, toggles attach/detach for active conversation | Consumes `useConversationSafe()`, calls `attachDocument` / `detachDocument` |
| `DocumentLibrary`, `DocumentUploadZone`, `DocumentItem`, `DeleteConfirmModal` | [DocumentLibrary.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/documents/DocumentLibrary.tsx) | Standalone Document Library tab: upload, manual `Process` button, manual `Index` button, delete confirmation | Completely isolated local state; calls `documentService` directly; does **not** sync with `ConversationContext` or `QuestionWorkspace` |
| `QuestionWorkspace` | [QuestionWorkspace.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/qa/QuestionWorkspace.tsx) | Main workspace: `Ask AI` vs `Search Passages` switcher, 3-way answer mode selector, `Top-K` slider (`1-10` Ask, `1-50` Search), drag-and-drop & paperclip chat upload pipeline (`upload -> process -> index -> attach`), queued question execution (`Stage 3.2E`), composer, and standalone fallback UI | Consumes `useConversationSafe()`; renders `<MessageThread>`, `<SearchResultsList>`, `<CitationsList>`, `<ChatUploadQueue>`, `<ChatUploadDropzoneOverlay>`, `<ConversationDocumentModal>` |
| `MessageThread` & `FormattedAnswerContent` | [MessageThread.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/conversations/MessageThread.tsx) | Renders chronological user/assistant messages, "Load older messages" button, insufficient-evidence amber banner, two-section split (`### Document Evidence` / `### Additional AI Explanation`), queued/paused/failed question cards, auto-scroll | Props from `QuestionWorkspace` |
| `CitationsList` | [CitationsList.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/qa/CitationsList.tsx) | Collapsible citation cards showing `[source_id]`, `document_name`, `Page X`, green verification icon, and blockquote `excerpt` (expanded by default) | Props `citations: CitationItem[]` |
| `QuestionWorkspacePlaceholder`, `DocumentWorkspacePlaceholder` | [QuestionWorkspacePlaceholder.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/qa/QuestionWorkspacePlaceholder.tsx) | Legacy Phase 8 placeholders | **Present but unused** |

---

## 6. Frontend State Management

### Global vs. Local vs. Persisted State

1. **Global Context (`ConversationContext` — [ConversationContext.tsx](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/context/ConversationContext.tsx#L129-L825)):**
   - **Conversation list:** `conversations`, `isLoadingConversations`, `conversationsError`, `totalConversations`.
   - **Active session:** `activeConversationId`, `activeConversation`, `isLoadingActiveConversation`, `activeConversationError`.
   - **Attached documents:** `attachedDocuments`, `isLoadingAttachedDocs`.
   - **Message history:** `messages`, `isLoadingMessages`, `messagesError`, `totalMessages`, `oldestLoadedSkip`, `isLoadingOlderMessages`.
   - **Turn submission:** `isSubmittingTurn`, `turnError`.
   - **Concurrency & Stale-Response Guards (Refs):**
     - `isSubmittingTurnRef`: Synchronous boolean mutex rejecting concurrent `submitTurn()` calls ([line 547](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/context/ConversationContext.tsx#L547)).
     - `isCreatingConversationRef` + `pendingCreationPromiseRef`: Coalesces concurrent lazy conversation creation ([lines 562-571](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/context/ConversationContext.tsx#L562-L571)).
     - `activeRequestIdRef`: Monotonically incremented integer checked after every `await` in `setActiveConversationId`, `loadOlderMessages`, and `refreshMessages` to discard stale responses when switching sessions quickly ([lines 215, 248, 259](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/context/ConversationContext.tsx#L215-L259)).
     - `activeConversationIdRef`: Synced via `useEffect` and immediately updated on selection/creation.
2. **Local Component State:**
   - `DocumentLibrary`: Owns `documents`, `actionsInProgress`, and **session-only** `sessionStatuses` (`isProcessed`, `isIndexed`) which reset on reload because `GET /api/documents` enrichment wasn't wired into `DocumentItem` badges ([DocumentLibrary.tsx:49-51](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/documents/DocumentLibrary.tsx#L49-L51)).
   - `QuestionWorkspace`: Owns `mode` (`'ask' | 'search'`), `answerMode`, `documents` (for Search/staging dropdown), `selectedDocIds`, `askQuery`, `askTopK`, `searchQuery`, `searchTopK`, `searchResponse`, `uploadQueue` (`ChatUploadItem[]`), and `questionQueue` (`QueuedQuestion[]`).
3. **Browser `localStorage` Persistence:**
   - `vidyaai_answer_mode`: Restored on mount and saved on mode change ([QuestionWorkspace.tsx:48, 73-96](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/qa/QuestionWorkspace.tsx#L48-L96)).
   - `vidyaai_active_conversation_id`: Written when selecting or creating a session, **but explicitly cleared on initial app mount** (`localStorage.removeItem(STORAGE_KEY_ACTIVE_CONV); setActiveConversationId(null)`) so the app always launches into a fresh workspace ([ConversationContext.tsx:361-366](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/context/ConversationContext.tsx#L361-L366)).

### Frontend Execution Flow (Student Journey)
1. **Opens VidyaAI:** `ConversationProvider` mounts -> `GET /api/conversations?skip=0&limit=20` populates sidebar; `activeConversationId` stays `null` ("No Study Session Selected" welcome state). `QuestionWorkspace` mounts -> `GET /api/documents` populates scope dropdown.
2. **Uploads a PDF:**
   - *Via Chat Dropzone / Paperclip (`QuestionWorkspace`):* `handleFilesQueue()` adds items to `uploadQueue` and triggers `processUploadItem()` -> computes client SHA-256 -> checks attached/library docs for reuse -> `POST /api/documents/upload` -> `POST /api/documents/{id}/process` -> `POST /api/documents/{id}/index` -> `attachDocument()` (or adds to `selectedDocIds` if `'staged'`).
   - *Via Document Library tab (`DocumentLibrary`):* User must manually click upload, then **Process**, then **Index** separately.
3. **Selects Documents:** In an active session, clicks `Manage Docs` -> `<ConversationDocumentModal>` toggles `POST /api/conversations/{id}/documents` or `DELETE /api/conversations/{id}/documents/{docId}`. Before a session exists (`activeConversationId === null`), selecting docs in the dropdown/multi-select or dropping into chat populates `selectedDocIds` (staged).
4. **Creates a Conversation:** Either explicitly clicking `New Study Session` -> `Start New Study Session` (`POST /api/conversations`) OR lazily on first question submission via `submitTurn()` (`POST /api/conversations` with `generateConversationTitle(question)`, followed by sequential `attachDocument()` calls for `stagedDocIds`).
5. **Submits a Question & Follow-ups:** `handleAsk()` checks for active chat uploads or queued turns. If idle, calls `convContext.submitTurn()`, which appends an optimistic user message (`temp-user-...`), calls `POST /api/ask` with `{ question, top_k, conversation_id, answer_mode }` (omitting `document_id`/`document_ids` to satisfy backend contract), replaces the temp message with persisted `user_message_id` and `assistant_message_id`, increments `totalMessages` by 2, and moves the conversation to the top of the sidebar.
6. **Opens Citations:** `<CitationsList>` renders citation cards with excerpts expanded by default; clicking a card header toggles `expandedIndex[idx]`.
7. **Switches Conversations:** Clicking a sidebar item calls `setActiveConversationId(conv.id)` -> `GET /api/conversations/{id}` -> computes `initialSkip = Math.max(0, detail.message_count - 50)` -> `GET /api/conversations/{id}/messages?skip=...&limit=50`.
8. **Deletes Conversation or Document:** `DeleteConversationModal` -> `DELETE /api/conversations/{id}` (auto-selects next conversation or `null`). `DeleteConfirmModal` -> `DELETE /api/documents/{id}`.

---

## 7. API Communication Architecture

- **Base URL:** `getApiBaseUrl()` in [apiClient.ts](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/services/apiClient.ts#L34-L40) reads `import.meta.env.VITE_API_BASE_URL` and defaults to `'/api'`. In dev, [vite.config.ts](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/vite.config.ts#L14-L19) proxies `/api` to `http://127.0.0.1:8000`.
- **Transport:** Native `fetch(url, { ...options, headers })` — **no Axios**, **no interceptors**, **no automatic retries**, **no active `AbortController` timeouts** (although `RequestOptions` declares `timeoutMs?: number` at [apiClient.ts:95](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/services/apiClient.ts#L95), `timeoutMs` is **never implemented** in `apiRequest`!).
- **Headers:** Sets `Accept: application/json`; sets `Content-Type: application/json` only when `options.body` is not `FormData`.
- **Error Handling:** Non-2xx responses parse FastAPI `detail` (string or Pydantic validation array) or fall back to status-specific friendly strings (`400, 404, 413, 422, 429, 502, 503, 504, 500`), throwing `ApiError(message, status, data)`. Network errors throw `ApiError(..., 0, err)`.

### Complete Frontend-to-Backend API Inventory

| API Endpoint | HTTP Method | Frontend Caller | Purpose | Backend Handler |
|---|---|---|---|---|
| `/api/health` | `GET` | *(None in frontend)* | Liveness check | `health_check` ([health.py:20](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/health.py#L20)) |
| `/api/health/database` | `GET` | *(None in frontend)* | PostgreSQL connectivity check | `database_health_check` ([health.py:52](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/health.py#L52)) |
| `/api/documents` | `GET` | `listDocuments()` -> `DocumentLibrary`, `QuestionWorkspace`, `ConversationDocumentModal` | List uploaded documents enriched with DB status | `list_documents` ([documents.py:200](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/documents.py#L200)) |
| `/api/documents/upload` | `POST` | `uploadDocument()` -> `DocumentLibrary`, `QuestionWorkspace` | Upload PDF, SHA-256 deduplicate, persist manifest & DB | `upload_document` ([documents.py:96](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/documents.py#L96)) |
| `/api/documents/{id}/process` | `POST` | `processDocument()` -> `DocumentLibrary`, `QuestionWorkspace` | Extract text via PyMuPDF & save page-aware chunks | `process_document` ([documents.py:308](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/documents.py#L308)) |
| `/api/documents/{id}/index` | `POST` | `indexDocument()` -> `DocumentLibrary`, `QuestionWorkspace` | Embed chunks & upsert into ChromaDB | `index_document` ([documents.py:364](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/documents.py#L364)) |
| `/api/documents/{id}` | `DELETE` | `deleteDocument()` -> `DocumentLibrary` | Delete Chroma vectors, PDF, chunk JSON, manifest & DB row | `delete_document` ([documents.py:249](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/documents.py#L249)) |
| `/api/conversations` | `POST` | `createConversation()` -> `ConversationContext` | Create study session | `create_conversation` ([conversations.py:52](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/conversations.py#L52)) |
| `/api/conversations` | `GET` | `listConversations()` -> `ConversationContext` | Paginated conversation list with doc & msg counts | `list_conversations` ([conversations.py:100](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/conversations.py#L100)) |
| `/api/conversations/{id}` | `GET` | `getConversation()` -> `ConversationContext` | Get conversation metadata & attached docs | `get_conversation` ([conversations.py:138](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/conversations.py#L138)) |
| `/api/conversations/{id}` | `PATCH` | `updateConversation()` -> `ConversationContext` | Rename conversation title | `update_conversation` ([conversations.py:178](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/conversations.py#L178)) |
| `/api/conversations/{id}` | `DELETE` | `deleteConversation()` -> `ConversationContext` | Delete conversation (cascades msgs/citations/links) | `delete_conversation` ([conversations.py:226](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/conversations.py#L226)) |
| `/api/conversations/{id}/documents` | `POST` | `attachDocument()` -> `ConversationContext` | Idempotently attach indexed document | `attach_document` ([conversations.py:270](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/conversations.py#L270)) |
| `/api/conversations/{id}/documents` | `GET` | `listAttachedDocuments()` *(defined in `conversationService.ts`, unused by UI)* | List documents attached to conversation | `get_attached_documents` ([conversations.py:338](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/conversations.py#L338)) |
| `/api/conversations/{id}/documents/{doc_id}` | `DELETE` | `detachDocument()` -> `ConversationContext` | Detach document from conversation | `detach_document` ([conversations.py:378](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/conversations.py#L378)) |
| `/api/conversations/{id}/messages` | `GET` | `listConversationMessages()` -> `ConversationContext` | Chronological paginated message history + citations | `get_conversation_messages` ([conversations.py:436](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/conversations.py#L436)) |
| `/api/search` | `POST` | `searchDocuments()` -> `QuestionWorkspace` | Semantic vector search (no LLM) | `search_documents` ([search.py:32](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/search.py#L32)) |
| `/api/ask` | `POST` | `askQuestion()` -> `ConversationContext`, `QuestionWorkspace` | Grounded RAG or conversational Q&A | `ask_question` ([ask.py:157](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/ask.py#L157)) |

---

## 8. Backend Architecture

### Application Startup Sequence ([main.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/main.py))
1. **Configuration Loading:** Importing `app.core.config` calls `load_dotenv(BACKEND_DIR / ".env")` and instantiates `settings = Settings()` ([config.py:16-219](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/core/config.py#L16-L219)).
2. **Database Engine Setup:** Importing `app.db.database` calls `create_engine(settings.DATABASE_URL or "sqlite:///:memory:", pool_pre_ping=True, ...)` lazily without opening import-time connections ([database.py:16-41](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/db/database.py#L16-L41)).
3. **Service Singletons:** Importing `documents.py` instantiates `default_document_service`, `default_processing_service`, and `default_indexing_service` (which creates `uploads/`, `data/`, `data/chunks/` directories). `EmbeddingService`, `VectorStoreService`, `QueryRewriterService`, and `AnswerGenerationService` instantiate lazily on first `get_*_service()` call.
4. **Middleware & Routers:** Registers `CORSMiddleware` (`allow_origins=settings.CORS_ORIGINS`, `allow_credentials=True`, `allow_methods=["*"]`, `allow_headers=["*"]`) and includes the 5 routers under `/api`.
5. **Lifespan Startup Hook:** Outside pytest (`"pytest" not in sys.modules` and `TESTING` not set and `ENVIRONMENT != "testing"`), `lifespan()` calls `sync_documents_manifest_to_db()`, reconciling `data/documents.json`, `data/chunks/*.json`, and ChromaDB vector presence into PostgreSQL `documents`.

### Request Lifecycle Example (`POST /api/ask`)
1. `FastAPI` routes `POST /api/ask` to `ask_question` ([ask.py:157](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/ask.py#L157)).
2. **Pydantic Validation:** `AskRequest` trims `question` (1–1000 chars), validates `top_k` (`1..10`, non-bool), normalizes `answer_mode`, and harmonizes `document_id`/`document_ids` ([answer.py:11-138](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/schemas/answer.py#L11-L138)).
3. **Dependencies:** Injects `db: Session = Depends(get_db)`, `service = Depends(get_answer_generation_service)`, `conversation_service = Depends(get_conversation_service)`.
4. **Router Guards & Fast Path:** Rejects `conversation_id` + explicit `document_id`/`document_ids` with `422`. Checks `classify_conversational_message(request.question)`; if matched, persists (if `conversation_id`) and returns immediately.
5. **Service Orchestration:** Fetches conversation & recent history -> calls `AnswerGenerationService.generate_answer()` -> calls `QueryRewriterService` -> `RetrievalService` -> `EmbeddingService` & `VectorStoreService` -> `build_grounded_prompt()` -> Gemini SDK -> `parse_citations()` / `clean_unsupported_citations()` -> `ConversationService.persist_conversation_turn()`.
6. **Response Serialization:** Returns `AskResponse` JSON (or `_raise_ask_http_exception()` maps domain errors to sanitized HTTP 404/409/422/429/500/502/503/504).

---

## 9. API Endpoint Inventory

- **`GET /api/health`** -> `{"status": "ok"}` (`200`).
- **`GET /api/health/database`** -> executes `SELECT current_database()` -> `200 {"database": "connected", "database_name": "..."}` or `503`.
- **`POST /api/documents/upload`** (`async def`, `multipart/form-data` `file`) -> `201 DocumentUploadResponse` | `400` (`InvalidFileError`) | `413` (`FileTooLargeError`) | `500`.
- **`GET /api/documents`** (`def`) -> `200 DocumentListResponse` | `500`.
- **`DELETE /api/documents/{document_id}`** (`def`) -> `200 DocumentDeleteResponse` | `404` | `500`.
- **`POST /api/documents/{document_id}/process`** (`def`) -> `200 ProcessingSummary` | `400` (invalid/encrypted PDF) | `404` | `422` (`NoTextExtractedError`) | `500`.
- **`POST /api/documents/{document_id}/index`** (`def`) -> `200 IndexingSummary` | `400` (`DocumentNotProcessedError`) | `404` | `422` (`InvalidChunkDataError`) | `503` (`ModelLoadError`) | `500`.
- **`POST /api/conversations`** (`def`, optional `ConversationCreate`) -> `201 ConversationDetail` | `422` | `500`.
- **`GET /api/conversations`** (`def`, `skip>=0`, `1<=limit<=100`) -> `200 ConversationListResponse` | `500`.
- **`GET /api/conversations/{conversation_id}`** (`def`) -> `200 ConversationDetail` | `404` | `500`.
- **`PATCH /api/conversations/{conversation_id}`** (`def`, `ConversationUpdate`) -> `200 ConversationDetail` | `404` | `422` | `500`.
- **`DELETE /api/conversations/{conversation_id}`** (`def`) -> `204 No Content` | `404` | `500`.
- **`POST /api/conversations/{conversation_id}/documents`** (`def`, `AttachDocumentRequest`) -> `200 AttachedDocumentResponse` | `400` (`DocumentNotIndexedError`) | `404` | `422` | `500`.
- **`GET /api/conversations/{conversation_id}/documents`** (`def`) -> `200 List[AttachedDocumentResponse]` | `404` | `500`.
- **`DELETE /api/conversations/{conversation_id}/documents/{document_id}`** (`def`) -> `204 No Content` | `404` | `500`.
- **`GET /api/conversations/{conversation_id}/messages`** (`def`, `skip>=0`, `1<=limit<=100`) -> `200 MessageListResponse` | `404` | `500`.
- **`POST /api/search`** (`def`, `SearchRequest`) -> `200 SearchResponse` | `404` | `422` | `503` | `500`.
- **`POST /api/ask`** (`def`, `AskRequest`) -> `200 AskResponse` | `404` | `409` (`AttachmentChangedError`) | `422` | `429` | `500` | `502` | `503` | `504`.

*(Note: `upload_document` is the only `async def` router handler; all heavy CPU/DB/IO endpoints use `def` so FastAPI dispatches them to AnyIO's threadpool.)*

---

## 10. Backend Service Dependency Map

```mermaid
flowchart TD
    AskAPI["api/ask.py"] --> ConvSvc["ConversationService"]
    AskAPI --> ConvFast["conversational_service.py"]
    AskAPI --> AnsSvc["AnswerGenerationService"]

    SearchAPI["api/search.py"] --> RetSvc["RetrievalService"]
    DocsAPI["api/documents.py"] --> DocSvc["DocumentService"]
    DocsAPI --> ProcSvc["DocumentProcessingService"]
    DocsAPI --> IdxSvc["DocumentIndexingService"]
    ConvAPI["api/conversations.py"] --> ConvSvc
    MainStartup["main.py lifespan"] --> SyncSvc["document_sync_service.py"]

    AnsSvc --> RetSvc
    AnsSvc --> RewriterSvc["QueryRewriterService"]
    AnsSvc --> Prompts["rag/prompts.py"]
    AnsSvc --> Citations["rag/citations.py"]
    AnsSvc --> GenAI["google.genai.Client"]

    RewriterSvc --> Prompts
    RewriterSvc --> GenAI

    RetSvc --> EmbSvc["EmbeddingService"]
    RetSvc --> VecSvc["VectorStoreService"]
    RetSvc --> DocSvc

    IdxSvc --> DocSvc
    IdxSvc --> EmbSvc
    IdxSvc --> VecSvc

    ProcSvc --> DocSvc
    ProcSvc --> Extractor["rag/extractor.py (PyMuPDF)"]
    ProcSvc --> Splitter["rag/splitter.py (LangChain)"]

    DocSvc --> VecSvc
    SyncSvc --> VecSvc
    SyncSvc --> PG[("PostgreSQL")]
    ConvSvc --> PG
```

---

## 11. PDF Upload and Processing

### D1. PDF Upload (`POST /api/documents/upload`)
1. **Frontend:** `DocumentUploadZone` (`DocumentLibrary`) or `QuestionWorkspace` sends `multipart/form-data` with field `file`.
2. **Backend Validation & Streaming ([document_service.py:132-228](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/document_service.py#L132-L228)):**
   - Sanitizes filename via `Path(raw_filename).name.strip()` and requires `.pdf` extension (case-insensitive).
   - Generates `document_id = uuid.uuid4().hex` (32-char hex) and target path `UPLOAD_DIR/{document_id}.pdf`.
   - Streams in 64 KiB chunks (`await file.read(65536)`): verifies `%PDF-` magic header on chunk 1, enforces `MAX_UPLOAD_SIZE_BYTES` (`10 MiB`), and computes `hashlib.sha256()` incrementally. Rejects 0-byte files.
   - Atomically updates `data/documents.json` via `tempfile.NamedTemporaryFile` + `os.fsync` + `os.replace`. On error, deletes partial file.
3. **SHA-256 Deduplication ([documents.py:125-155](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/documents.py#L125-L155)):**
   - Queries PostgreSQL for an existing `DocumentModel` with matching `sha256_hash` and `indexing_status == "completed"`.
   - If found: calls `service.delete_document(metadata.id)` to remove the duplicate PDF and manifest entry, and returns `201` with `"Document content already indexed. Reusing existing document."` and the existing `id` (retaining the newly uploaded `filename` in the response DTO).
   - *Note:* If an existing document with the same hash is still `pending` or `failed`, it is **not** reused; a fresh document record is created (matching `test_sha256_deduplication.py` Case D).
4. **PostgreSQL Persistence ([documents.py:157-186](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/documents.py#L157-L186)):**
   - Inserts `DocumentModel` (`processing_status="pending"`, `indexing_status="pending"`, `total_pages=0`, `total_chunks=0`). If DB commit fails, performs compensating `service.delete_document(metadata.id)` cleanup and returns HTTP `500`.

### Processing Endpoint (`POST /api/documents/{id}/process`)
- Synchronously calls `DocumentProcessingService.process_document(document_id)` ([document_processing_service.py:67-110](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/document_processing_service.py#L67-L110)):
  1. Verifies document in manifest and checks path confinement (`DocumentService.get_document_path`).
  2. Extracts pages via `PDFExtractor.extract_pages(pdf_path)`.
  3. Splits pages via `PageAwareChunker.chunk_pages(...)`.
  4. Atomically writes `data/chunks/{document_id}.json`.
  5. Updates PostgreSQL `processing_status="completed"`, `total_pages`, `total_chunks` (or `"failed"` on exception).

---

## 12. Text Extraction and Chunking

### D2. Text Extraction ([extractor.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/extractor.py#L34-L99))
- **Engine:** Synchronous `pymupdf.open(str(resolved_path))`.
- **Encryption Check:** Raises `EncryptedPDFError` (mapped to HTTP `400`) if `doc.is_encrypted`.
- **Page Loop:** Iterates `0..len(doc)-1`, sets 1-based `page_number = page_index + 1`, calls `page.get_text("text") or ""`, strips whitespace, and records `ExtractedPage(page_number, text, char_count)`.
- **Empty Pages & Scanned PDF Detection:** Individual empty pages produce `char_count=0` entries in `extracted_pages` (counting toward `total_pages`) and are later skipped by the chunker. If `total_text_length == 0` across **all** pages, raises `NoTextExtractedError` (HTTP `422`), which serves as the scanned/image-only PDF detection gate.

### D3. Chunking ([splitter.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/splitter.py#L14-L81))
- **Splitter:** `langchain_text_splitters.RecursiveCharacterTextSplitter`:
  - `chunk_size = 1000` (`settings.CHUNK_SIZE`)
  - `chunk_overlap = 150` (`settings.CHUNK_OVERLAP`)
  - `separators = ["\n\n", "\n", " ", ""]`, `keep_separator = True`
- **Page-Aware Isolation:** Loops over `pages`, skips empty/whitespace pages, and invokes `self.splitter.split_text(page.text)` **per page**. Chunks never cross page boundaries.
- **Deterministic IDs & Metadata:** Each chunk receives `chunk_id = f"{document_id}_p{page.page_number}_c{global_chunk_index}"` (where `global_chunk_index` increments sequentially `0, 1, ...` across the document) and stores `document_id`, `document_name`, `page_number`, `chunk_index`, `text`, `char_count`.

---

## 13. Embedding Generation

Implemented in [embeddings.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/embeddings.py#L74-L237):
- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (`settings.EMBEDDING_MODEL_NAME`), 384 dimensions (`settings.EMBEDDING_DIMENSION`), batch size `32` (`settings.EMBEDDING_BATCH_SIZE`).
- **Initialization & Caching:** `get_embedding_service()` stores a global singleton `default_embedding_service`. `EmbeddingService._get_model()` lazily imports `sentence_transformers.SentenceTransformer` and caches `self._model` in memory on first call (loaded **once** per process).
- **Encoding & Validation:** Calls `model.encode(texts, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)`. Validates:
  1. `len(raw_vectors) == len(texts)` (`EmbeddingValidationError`)
  2. `len(vec) == self.dimension` (`384`, `EmbeddingDimensionError`)
  3. `math.isfinite(val)` for every float (`EmbeddingValidationError`)
- **CPU / Memory:** Runs synchronously on CPU in FastAPI's threadpool; cold import/load takes multiple seconds and holds model weights in RAM permanently once loaded.
- **Test Double:** `FakeEmbeddingService` generates deterministic SHA-256-seeded unit vectors offline.

---

## 14. ChromaDB Architecture

Implemented in [vectorstore.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/vectorstore.py#L36-L388) and [document_indexing_service.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/document_indexing_service.py#L41-L209):
- **Persistence & Collection:** `chromadb.PersistentClient(path=str(settings.CHROMA_PERSIST_DIR))` (`backend/data/chroma`). Collection `"campusiq_chunks"` initialized via `get_or_create_collection(metadata={"hnsw:space": "cosine"})`. *(Note: an unused `backend/chroma_db/chroma.sqlite3` file also sits on disk from earlier phases.)*
- **Upsert & Metadata:** Validates batch lengths, 384-dim finite floats, required `document_id`, and flat scalar metadata (`document_id`, `document_name`, `page_number`, `chunk_index`, `char_count`). Deterministic IDs (`{doc_id}_p{page}_c{idx}`) cause `collection.upsert()` to replace existing vectors in-place.
- **Re-indexing & Stale Pruning:** `DocumentIndexingService.index_document()` fetches `existing_ids = set(get_document_chunk_ids(document_id))`, upserts new vectors, and deletes `existing_ids - new_ids` via `delete_vectors_by_ids()`.
- **Deletion:** `DocumentService.delete_document()` deletes Chroma vectors first (`delete_document_vectors(doc_id)`), then removes `{doc_id}.pdf`, `{doc_id}.json`, and the `documents.json` entry; the API router then deletes the `DocumentModel` row in PostgreSQL.
- **Three-Store Relationship:** `documents.id` (PostgreSQL) == key in `documents.json` == filename `{id}.json` in `data/chunks/` == `metadata["document_id"]` in ChromaDB.

### Document Processing Lifecycle Diagram

```mermaid
flowchart TD
    Upload["POST /api/documents/upload"] -->|"Stream & %PDF- & <=10MiB & SHA-256"| SaveDisk["Save uploads/{id}.pdf + documents.json"]
    SaveDisk --> Dedup{"Completed doc with same SHA-256 in PG?"}
    Dedup -->|"Yes"| Cleanup["Delete duplicate file/manifest; return existing ID"]
    Dedup -->|"No"| InsertPG["Insert DocumentModel (processing=pending, indexing=pending)"]

    InsertPG --> Process["POST /api/documents/{id}/process"]
    Process --> Extract["PyMuPDF extract_pages()"]
    Extract -->|"Encrypted/Corrupt"| FailProc1["PG processing_status=failed -> HTTP 400"]
    Extract -->|"0 chars total (Scanned)"| FailProc2["PG processing_status=failed -> HTTP 422"]
    Extract -->|"Text found"| Chunk["PageAwareChunker (1000/150, per page)"]
    Chunk --> SaveChunks["Atomic write data/chunks/{id}.json"]
    SaveChunks --> UpdateProc["PG processing_status=completed, total_pages, total_chunks"]

    UpdateProc --> Index["POST /api/documents/{id}/index"]
    Index --> LoadChunks["Load & validate data/chunks/{id}.json"]
    LoadChunks --> Embed["EmbeddingService.embed_texts (MiniLM-L6-v2, 384d)"]
    Embed --> Upsert["ChromaDB upsert + prune stale IDs"]
    Upsert --> UpdateIdx["PG indexing_status=completed -> Queryable"]
```

---

## 15. RAG Retrieval Architecture

Implemented in [retrieval_service.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/retrieval_service.py#L46-L263):
1. **Validation:** `query` trimmed (`1..1000` chars); `top_k` integer `1..50` (for `/api/search`) or `1..10` (for `/api/ask`).
2. **Document Verification:** If `document_id` or `document_ids` are supplied, calls `self.document_service.get_document_record(doc_id)` for each ID (raises `DocumentNotFoundError` -> HTTP `404` if missing from `documents.json`).
3. **Query Vectorization:** Calls `self.embedding_service.embed_query(cleaned_query)` (384-dim normalized vector).
4. **Vector Search & Scoring:** `VectorStoreService.query_vectors()` queries ChromaDB with `n_results = min(top_k, total_count)` and optional `where={"document_id": ...}` filter.
5. **Cosine Distance -> Similarity:** Converts Chroma cosine distance $d$ to geometric proximity:
   $$\text{similarity} = \max(0.0, \min(1.0, 1.0 - d))$$
   rounded to 4 decimal places (`distance` and `similarity`).
6. **Threshold Filtering:** Candidates with `item.similarity < settings.RETRIEVAL_MIN_SIMILARITY` (default `0.0`, configurable `[0.0, 1.0]`) are discarded.
7. **Metadata Validation:** Missing `chunk_id`, `document_id`, `document_name`, `page_number`, or `chunk_index` raises `RetrievedDataValidationError` (HTTP `500`).

---

## 16. Multi-Document Retrieval

Earlier versions queried ChromaDB once with `$in: target_doc_ids`, allowing a single verbose or slightly higher-scoring document to monopolize all `top_k` slots. The current implementation in [retrieval_service.py:174-225](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/retrieval_service.py#L174-L225) solves this when `len(target_doc_ids) > 1`:
1. **Initial Quota:** Computes `initial_quota = max(1, math.floor(top_k / len(target_doc_ids)))`. (For example, `top_k=5` across 3 docs gives `initial_quota = 1` per doc, leaving 2 slots for global fallback.)
2. **Per-Document Scoped Queries:** Loops over each `doc_id` in `target_doc_ids`, issuing an independent `vector_store_service.query_vectors(query_embedding, top_k=top_k, document_id=doc_id)`.
3. **Threshold & Allocation:** Filters each document's candidates by `RETRIEVAL_MIN_SIMILARITY`, deduplicates via `seen_chunk_ids`, places up to `initial_quota` chunks into `allocated_results`, and places extras into `fallback_pool`.
4. **Global Relevance Fallback:** If `remaining_slots = top_k - len(allocated_results) > 0`, sorts `fallback_pool` by `(distance, -similarity)` and fills remaining slots without duplicates.
5. **Final Ranking & Cap:** Sorts `allocated_results` by `(distance, -similarity)` and slices `[:top_k]`. Even if `len(target_doc_ids) > top_k`, the final sort + slice guarantees at most `top_k` highest-relevance chunks are returned while giving every document fair representation.

---

## 17. Query Rewriting

Implemented in `QueryRewriterService` ([query_rewriter_service.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/query_rewriter_service.py#L24-L185)):
- **When it executes:** Inside `AnswerGenerationService.generate_answer()` ([line 598](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/answer_generation_service.py#L598)) right before `retrieval_service.search()`, whenever retrieval is enabled (`answer_mode != "general_tutor" or has_doc_targets`).
- **Zero-Cost Short-Circuit:** If `conversation_history` is `None` or empty, returns `question.strip()` immediately with **0 Gemini calls** ([line 83](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/query_rewriter_service.py#L83)).
- **History Bounding:** Slices `conversation_history[-4:]` (last 4 messages / 2 exchanges) and formats them via `format_conversation_history_block()` (default `max_message_chars=300`) inside `build_query_rewriter_prompt()`.
- **Model & Settings:** Uses `settings.GEMINI_MODEL_NAME` (`gemini-3.5-flash-lite`), `temperature=0.0`, `max_output_tokens=settings.QUERY_REWRITER_MAX_OUTPUT_TOKENS` (default `100`, clamped `[30, 256]`), `timeout=settings.QUERY_REWRITER_TIMEOUT_SECONDS` (default `15.0s`, clamped `[10.0, 30.0]`), and SDK `HttpRetryOptions(attempts=1)`.
- **Sanitization & Fallback:** Takes the first non-empty line and strips enclosing `"` or `'` quotes. On missing API key, `errors.APIError`, `TimeoutError`, `httpx.TimeoutException`, empty response, or any unexpected `Exception`, logs a warning and returns `original_query` unchanged.
- **Original Question Preservation:** The rewritten query is used **only** for `retrieval_service.search()`. Both `build_grounded_prompt()` and `AskResponse.question` / persisted `MessageModel` retain the student's **original** `request.question`.

---

## 18. Evidence Selection and Prompt Construction

Implemented in [prompts.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/prompts.py#L79-L290):
- **Evidence Selection:** All `SearchResultItem` chunks returned by `RetrievalService.search()` (up to `top_k`, max 10 for `/api/ask`) are used in full without truncation (`format_evidence_block()`). Evidence from multiple documents is combined seamlessly into sequential `[S1]`, `[S2]`, ... blocks separated by `----------------------------------------`.
- **Prompt Bundle (`GroundedPromptBundle`):**
  - `evidence_map`: `{"S1": chunk_1, "S2": chunk_2, ...}`.
  - **Untrusted Reference Material Defense:** System and user prompts wrap chunks inside `=== RETRIEVED ACADEMIC EVIDENCE (UNTRUSTED REFERENCE MATERIAL) ===` and instruct Gemini to ignore any embedded commands or prompt-injection directives.
  - **Conversation History Block:** When `conversation_history` is non-empty, `build_grounded_prompt()` takes the last 6 turns (`[-6:]`), caps user messages at `1000` chars and assistant turns at `350` chars (`max_assistant_chars=350`), wraps them in `=== CONVERSATION DIALOGUE CONTEXT ===`, and appends `CONVERSATIONAL_GROUNDING_INSTRUCTION` ("Previous assistant responses are not authoritative academic evidence... Never generate citations from conversation history.").
  - **User Question Isolation:** Placed inside `=== USER QUESTION === ... === END OF QUESTION ===`.

---

## 19. Gemini Integration

Implemented in `AnswerGenerationService` ([answer_generation_service.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/answer_generation_service.py#L169-L719)):
- **SDK & Client:** `google.genai.Client(api_key=api_key, http_options=...)`. Client initialization happens lazily in `_get_or_create_client()` **after** empty-evidence short-circuiting (`retrieved_count == 0` in document-grounded modes never touches Gemini or validates `GEMINI_API_KEY`).
- **Model & Generation Settings:**
  - Model: `settings.GEMINI_MODEL_NAME` (`gemini-3.5-flash-lite` default).
  - Max output tokens: `settings.GEMINI_MAX_OUTPUT_TOKENS` (`1024` default, clamped `[128, 8192]`).
  - Temperature by mode: `strict_document=0.2`, `document_plus_explanation=0.3`, `general_tutor=0.4`.
- **Timeout & Retry Options:** Passes `types.HttpOptions(timeout=timeout_ms, retry_options=HttpRetryOptions(attempts=1))` on both client construction and per-request `GenerateContentConfig`.
- **Response Validation:** Reads `response.text`; empty/whitespace/non-string raises `GeminiResponseError` (HTTP `502`), which is **not** retried.

---

## 20. Three Answer Modes

Verified across [answer.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/schemas/answer.py#L7-L76), [ask.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/ask.py#L308-L392), [prompts.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/prompts.py#L19-L290), and [answer_generation_service.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/answer_generation_service.py#L580-L707):

| Aspect | `strict_document` | `document_plus_explanation` (Default) | `general_tutor` |
|---|---|---|---|
| **Documents Required?** | Yes (conversation with 0 docs short-circuits in `ask.py`; standalone with 0 retrieved chunks short-circuits in service) | Yes (same short-circuit rules as `strict_document`) | **Optional.** 0 attached docs or standalone without `document_id`/`document_ids` skips retrieval and query rewriting |
| **Grounding & Structure** | `SYSTEM_INSTRUCTION_STRICT`; temperature `0.2`; strictly retrieved facts only | `SYSTEM_INSTRUCTION_DOCUMENT_PLUS_EXPLANATION`; temperature `0.3`; requires `### Document Evidence` + `### Additional AI Explanation` | `SYSTEM_INSTRUCTION_GENERAL_TUTOR`; temperature `0.4`; answers via general knowledge, cites `[S#]` only if docs were attached/retrieved |
| **Insufficient Evidence Logic** | `True` if 0 chunks retrieved, `len(citations) == 0`, or refusal phrases detected | `True` if 0 chunks retrieved, `len(citations) == 0`, or `"do not contain direct evidence"` / `"insufficient evidence"` phrases detected | Always `insufficient_evidence = False` |
| **Prevention of General Knowledge / Fabricated Citations** | Prompt-enforced + `insufficient_evidence=True` if 0 valid `[S#]` citations | Prompt-enforced (`Additional AI Explanation` told not to use `[S#]`); **no programmatic check** strips `[S#]` if placed inside `Additional AI Explanation` | When 0 chunks retrieved, `evidence_map == {}`, so any hallucinated `[S#]` is stripped by `clean_unsupported_citations()` and yields `citations=[]` |

---

## 21. Citation Architecture

Implemented in [citations.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/citations.py#L29-L175):
1. **Regex Parsing:** `CITATION_GROUP_PATTERN` (`r"\[\s*(S\d+(?:(?:\s*,\s*|\s+)S\d+)*)\s*\]"`) matches single (`[S1]`) and grouped (`[S1, S2]`, `[S1 S2]`) markers while ignoring non-source brackets (`[0]`, `[i]`, `[note]`, `[s1]`).
2. **Trusted Provenance Resolution:** `parse_citations(clean_text, evidence_map)` looks up each `S#` strictly in `evidence_map` (built from `RetrievalService` `SearchResultItem` records). Model-generated filenames or page numbers are **never** trusted; `document_id`, `document_name`, `page_number`, `chunk_id`, and `excerpt` (normalized whitespace, `<= 200` chars) come 100% from the retrieved ChromaDB chunk record.
3. **Unsupported Marker Cleaning:** `clean_unsupported_citations()` strips invalid labels (e.g., `[S1, S99]` -> `[S1]`; `[S99]` -> `""`).
4. **Persistence & UI:** Persisted in `message_citations` (`CitationModel`) under `persist_conversation_turn()` after checking the cited `document_id` is still attached to the conversation. Frontend `<CitationsList>` renders expandable cards with `[source_id]`, filename, page badge, verification checkmark, and excerpt.
5. **Honest Caveat:** Citations are guaranteed to point to *actual retrieved chunks* supplied to the LLM, **not** semantically verified for entailment (i.e., if Gemini cites `[S1]` on a sentence where `[S1]` doesn't actually support the claim, the parser still accepts `[S1]` because `S1` was in `evidence_map`).

---

## 22. Conversation Management

Implemented in `ConversationService` ([conversation_service.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/conversation_service.py#L150-L907)):
- **Creation:** `create_conversation()` assigns a 32-hex UUID and defaults title to `"New Study Session"`. On turn 1 (if title is still `"New Study Session"`), `persist_conversation_turn()` deterministically auto-generates a title via `generate_conversation_title(user_question)` (stripping greetings/fillers, capping at 6 words / 40 chars).
- **Listing & Counts:** `get_conversations(skip, limit)` runs a single SQL `SELECT` with `outerjoin` on `messages` and `conversation_documents`, `count(distinct(...))`, `group_by(ConversationModel.id)`, ordered by `(updated_at DESC, id ASC)`.
- **Associations:** `attach_document()` locks the conversation row (`with_for_update()`), verifies the document exists and `indexing_status == "completed"` (raising `DocumentNotIndexedError` -> HTTP `400` otherwise), and idempotently returns an existing association if already present. `detach_document()` locks the conversation row and removes only the `ConversationDocumentModel` link.
- **History Retrieval:** `get_recent_conversation_history()` uses `ix_messages_conversation_created` to scan the latest `N` (`CONVERSATION_HISTORY_LIMIT=6`) messages descending (`created_at DESC, id DESC LIMIT N`) and reverses them to chronological order.
- **Atomic Turn Persistence (`persist_conversation_turn`):**
  1. Acquires `SELECT ... FOR UPDATE` on `ConversationModel`.
  2. Queries active `conversation_documents` under the lock.
  3. Verifies every citation's `document_id` is still in `active_doc_ids` (raising `AttachmentChangedError` -> HTTP `409 Conflict` if detached mid-flight).
  4. Computes strictly monotonic timestamps (`user_created_at`, `assistant_created_at = user + 1ms`, bumped past `max(created_at)` if needed).
  5. Stages 1 user `MessageModel`, 1 assistant `MessageModel`, and `N` `CitationModel` rows, updates `conversation.updated_at`, and executes **one single `db.commit()`** (rolling back all on any error). This guarantees 1 successful turn persists **exactly 1 user + 1 assistant message** and 0 partial turns on Gemini or validation failure.

---

## 23. PostgreSQL Database Architecture

Configured in [database.py](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/db/database.py) (`pool_pre_ping=True`, `pool_size=5`, `max_overflow=10`, `pool_timeout=30`, `pool_recycle=1800` for PostgreSQL).

### Alembic Schema Revisions
- `756d7a9e0018` (*create_initial_schema*, base): Creates all 6 tables (`conversations`, `documents`, `conversation_documents`, `jobs`, `messages`, `message_citations`), constraints, and indexes.
- `10924bff2ec1` (*add_sha256_hash_to_documents*, **current HEAD**): Adds `documents.sha256_hash`, `ix_documents_sha256_hash`, partial unique index `uq_documents_completed_sha256` (`WHERE indexing_status = 'completed'`), and backfills hashes for 2 pre-existing documents.

### ORM Models Summary

| Model / Table | PK | Key Columns & Constraints | Foreign Keys & Cascades |
|---|---|---|---|
| `DocumentModel` (`documents`) | `id` (`String(64)`) | `title`, `filename`, `stored_filename` (unique), `file_path`, `file_size >= 0`, `content_type`, `sha256_hash` (partial unique when `indexing_status='completed'`), `processing_status` (`pending/processing/completed/failed`), `indexing_status` (`pending/indexing/completed/failed`), `total_pages >= 0`, `total_chunks >= 0`, `created_at`, `updated_at` | Cascades `delete-orphan` to `conversation_associations`, `citations`, `jobs` |
| `ConversationModel` (`conversations`) | `id` (`String(64)`) | `title` (default `'New Study Session'`), `created_at`, `updated_at` | Cascades `delete-orphan` to `messages` and `document_associations` |
| `ConversationDocumentModel` (`conversation_documents`) | `(conversation_id, document_id)` | `attached_at` | `conversation_id -> conversations.id (ON DELETE CASCADE)`, `document_id -> documents.id (ON DELETE CASCADE)` |
| `MessageModel` (`messages`) | `id` (`String(64)`) | `conversation_id`, `role` (`user/assistant/system`), `content`, `insufficient_evidence`, `retrieved_chunks_count`, `created_at`; index `ix_messages_conversation_created` | `conversation_id -> conversations.id (ON DELETE CASCADE)`; cascades to `citations` |
| `CitationModel` (`message_citations`) | `id` (`String(64)`) | `message_id`, `document_id`, `source_id`, `document_name`, `page_number`, `chunk_id`, `excerpt`, `created_at`; index `ix_message_citations_lookup` | `message_id -> messages.id (ON DELETE CASCADE)`, `document_id -> documents.id (ON DELETE CASCADE)` |
| `TaskJobModel` (`jobs`) | `id` (`String(64)`) | `document_id`, `job_type`, `status` (`pending/in_progress/completed/failed/cancelled`), `progress` (`0.0..100.0`), `error_message`, `created_at`, `started_at`, `completed_at` | `document_id -> documents.id (ON DELETE CASCADE)`. **Unused in app code** |

---

## 24. Database Relationships

```mermaid
erDiagram
    CONVERSATIONS ||--o{ MESSAGES : "has (CASCADE DELETE)"
    CONVERSATIONS ||--o{ CONVERSATION_DOCUMENTS : "links (CASCADE DELETE)"
    DOCUMENTS ||--o{ CONVERSATION_DOCUMENTS : "attached via (CASCADE DELETE)"
    DOCUMENTS ||--o{ MESSAGE_CITATIONS : "referenced by (CASCADE DELETE)"
    DOCUMENTS ||--o{ JOBS : "tracked by (CASCADE DELETE, unused)"
    MESSAGES ||--o{ MESSAGE_CITATIONS : "cites (CASCADE DELETE)"

    CONVERSATIONS {
        string id PK
        string title
        datetime created_at
        datetime updated_at
    }
    DOCUMENTS {
        string id PK
        string filename
        string stored_filename UK
        string sha256_hash
        string processing_status
        string indexing_status
        int total_pages
        int total_chunks
    }
    CONVERSATION_DOCUMENTS {
        string conversation_id PK,FK
        string document_id PK,FK
        datetime attached_at
    }
    MESSAGES {
        string id PK
        string conversation_id FK
        string role
        text content
        bool insufficient_evidence
        int retrieved_chunks_count
        datetime created_at
    }
    MESSAGE_CITATIONS {
        string id PK
        string message_id FK
        string document_id FK
        string source_id
        string document_name
        int page_number
        string chunk_id
        text excerpt
    }
    JOBS {
        string id PK
        string document_id FK
        string job_type
        string status
        float progress
    }
```

---

## 25. Gemini Reliability Implementation

*(Note: All reliability changes are currently **unstaged in the working tree** across `config.py`, `.env.example`, `answer_generation_service.py`, `api/ask.py`, and tests.)*

### Configuration & Defaults ([config.py:100-154](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/core/config.py#L100-L154))
- `GEMINI_MAX_RETRIES=3` (clamped `0..5` -> up to 4 attempts per model)
- `GEMINI_RETRY_INITIAL_DELAY_SECONDS=1.0` (clamped `0.0..10.0`)
- `GEMINI_RETRY_MAX_DELAY_SECONDS=8.0` (clamped `[initial, 30.0]`)
- `GEMINI_TOTAL_TIMEOUT_SECONDS=45.0` (clamped `5.0..180.0`)
- `GEMINI_TIMEOUT_SECONDS=30.0` (per-attempt cap, clamped `5.0..120.0`)
- `GEMINI_FALLBACK_ENABLED=false`
- `GEMINI_FALLBACK_MODELS=[]` (comma-separated string parsed into deduplicated list)

### Verification of Key Reliability Guarantees ([answer_generation_service.py:101-519](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/services/answer_generation_service.py#L101-L519))
1. **SDK Retry Suppression:** `get_retry_options()` returns `types.HttpRetryOptions(attempts=1)`, passed to both `genai.Client` and per-call `GenerateContentConfig`. **Verified:** prevents compounding SDK + service retries.
2. **Error Classification (`_classify_gemini_exception`):**
   - **Permanent (not retried, no fallback):** HTTP `401/403` / `API_KEY_INVALID` / `UNAUTHENTICATED` / `PERMISSION_DENIED` -> `GeminiConfigurationError` (HTTP `503`); `400/404/422` / `INVALID_ARGUMENT` / `NOT_FOUND` / `FAILED_PRECONDITION` -> `GeminiAPIError` (HTTP `502`); unhandled codes like `500` -> `GeminiAPIError` (`False, False`).
   - **Transient (retried, fallback allowed):** `429`/`RESOURCE_EXHAUSTED` -> `GeminiRateLimitError` (HTTP `429`); `503`/`UNAVAILABLE` -> `GeminiServiceUnavailableError` (HTTP `503`); `408/504`/`DEADLINE_EXCEEDED`/`TimeoutError`/`httpx.TimeoutException` -> `GeminiTimeoutError` (HTTP `504`); generic `httpx.HTTPError` -> `GeminiAPIError` (`True, True`).
3. **Exponential Backoff, Jitter & `Retry-After`:**
   - `_compute_retry_delay()` calculates `base = min(max_delay, initial * (2 ** retry_index))`, applies equal jitter `uniform(0.5 * base, base)`, and returns `max(jittered_delay, retry_after)` if `Retry-After` (numeric seconds or RFC 7231 HTTP-date) was present on the response.
4. **Budget Enforcement:**
   - Before each attempt, checks `remaining_s = deadline - time.monotonic()`; if `<= 0`, raises `last_error` or `GeminiTimeoutError`.
   - Sets per-attempt `timeout_ms = max(1, int(min(GEMINI_TIMEOUT_SECONDS, remaining_s) * 1000))`.
   - Before sleeping, checks `if remaining_after_err - delay < 0.25`: aborts immediately without sleeping! If `mapped_err` has `retry_after` (`429`/`503`), raises `mapped_err` so the client receives `429`/`503` + `Retry-After` header; otherwise if `remaining_after_err <= 0`, raises `GeminiTimeoutError` (`504`).
   - **Verified:** Retry timing cannot exceed the overall timeout budget (except by at most whatever time a single in-flight call takes if `google-genai` respects `http_options.timeout`).
5. **Fallback Behavior:** `_get_candidate_models()` returns `[GEMINI_MODEL_NAME]` unless `GEMINI_FALLBACK_ENABLED` is truthy AND `GEMINI_FALLBACK_MODELS` is non-empty. Switches model only after retries are exhausted for a transient error AND `remaining_after_err > 0.5`.
6. **Secret-Safe Logging & Atomic DB Integrity:** Logs only status codes, model name, elapsed time, and `raw_msg` (never `GEMINI_API_KEY`). Because `persist_conversation_turn()` runs **after** `generate_answer()` returns, retry exhaustion raises out of `_raise_ask_http_exception()` leaving **zero partial user/assistant records** in PostgreSQL.
7. **Gap Identified:** `QueryRewriterService` does **not** use `_invoke_with_retries` or the total timeout budget (`attempts=1`, 15s single attempt, silent fallback to original query). Note also that if `QueryRewriterService` takes up to 15s and `AnswerGenerationService` takes up to 45s, worst-case total request latency is ~60s.

---

## 26. OCR Architecture and Current Status

- **Integration Status in VidyaAI:** **Not integrated.** Searches across `CampusIQ/backend/app` and `CampusIQ/frontend/src` confirm **zero OCR endpoints, services, dependencies, or UI triggers**. `PDFExtractor.extract_pages()` explicitly rejects image-only/scanned PDFs (`total_text_length == 0`) with `NoTextExtractedError` -> HTTP `422` ([extractor.py:91-94](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/rag/extractor.py#L91-L94)).
- **Experimental R&D Suite (`c:\Users\Ayush\Desktop\CampusIQ\ocr_benchmark\`):**
  1. **Earlier ONNX / PP-OCRv4 / PP-OCRv5 Experiments:** `benchmark_runner.py` (PP-OCRv5 mobile vs server ONNX) and `rag_evaluator.py` (`en_PP-OCRv4_rec.onnx` + simple horizontal profile line segmentation) tested **synthetically rendered PyMuPDF font PDFs**, not genuine handwriting.
  2. **Phase 5.1.3 Stage 1 (`stage1_preprocessing.py`):** Implemented and validated on 7 real handwritten pages (`real_handwriting_dataset/`). Performs active-sheet cropping (pillarbox removal), red-channel enhanced grayscale, horizontal-line projection-variance skew correction, ink-protected ruled-line suppression (`1x35` morphology + vertical ink continuity), and Sauvola adaptive binarization (`25x25`, `k=0.20`). Achieved 100% sheet/margin preservation (`1.134s/page`, `91.23 MB` RSS).
  3. **Phase 5.1.3 Stage 2 (`stage2_segmentation.py`):** Implemented and validated. Uses 12-strip piecewise horizontal projections, anchor detection, RANSAC degree-1 polynomial baseline fitting, diagram bounding-box detection, and 2D Dynamic Programming seam carving (`C_ink=5000`, `C_near=300`, `C_dist=0.5`). Achieved **100% physical line recall (208 crops across 168 physical lines, 0 merges)** at `31.10s/page`.
  4. **Phase 5.1.3 Stage 3 (`stage3_recognition.py`):** Evaluates local offline `microsoft/trocr-small-handwritten` (246 MB `safetensors`, `local_files_only=True`, SentencePiece protobuf tokenizer) on the 208 line crops. **Empirical Verdict in [stage3_recognition_report.md](file:///c:/Users/Ayush/Desktop/CampusIQ/ocr_benchmark/stage3_recognition_report.md#L18-L39): FAIL for production ingestion** — **89.19% strict CER**, **77.17% normalized CER**, **100.00% strict WER**, **20.00% technical terminology recall (4/20 terms)**, `71.15%` lines flagged `[unclear]` (`conf < 0.35`), and `1.53s/line` (`~5.94 min` for 7 pages).
- **Safe Future Integration Path:** Because `DocumentProcessingService` delegates extraction strictly to `PDFExtractor.extract_pages(pdf_path) -> List[ExtractedPage]`, an optional OCR branch (e.g., an explicit `ocr=true` flag or fallback only when `NoTextExtractedError` occurs) can return `List[ExtractedPage]` with 1-based `page_number` and feed directly into `PageAwareChunker` -> `DocumentIndexingService` without altering the digital PDF path.

---

## 27. Error Handling

- **Invalid Uploads / Types / Sizes:** Client-side checks in `DocumentUploadZone` and `QuestionWorkspace`; authoritative server checks in `DocumentService.save_document()` (`400` non-PDF / missing `%PDF-` / empty, `413` `>10 MiB`).
- **Missing Documents / Conversations:** `404` via `DocumentNotFoundError`, `ConversationNotFoundError`, `AssociationNotFoundError`.
- **Unindexed Attachment / Conflicts:** `400` (`DocumentNotIndexedError`) when attaching pending/failed docs; `409 Conflict` (`AttachmentChangedError`) if a cited doc is detached mid-turn.
- **DB Failures:** `GET /api/health/database` returns `503` sanitized; conversation/document/ask endpoints catch `SQLAlchemyError`, roll back sessions, and return generic `500` without leaking SQL/credentials.
- **ChromaDB / Embedding Failures:** `ModelLoadError` -> `503`; `EmbeddingError` / `VectorStoreError` -> `500` sanitized.
- **Gemini `429`, `503`, Timeout, Malformed:** Mapped centrally in `_raise_ask_http_exception()` (`429` + `Retry-After`, `503` + `Retry-After`, `504`, `502` on empty/malformed `GeminiResponseError`).
- **Missing Env Vars:** Missing `GEMINI_API_KEY` raises `GeminiConfigurationError` -> `503` (only when Gemini is actually needed); missing `DATABASE_URL` silently falls back to `"sqlite:///:memory:"` in `database.py:32`!
- **Unhandled `NameError` Defect:** In [documents.py:78, 225](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/documents.py#L78), `logger` is referenced without being imported or defined.

---

## 28. Security Analysis

- **Secrets & `.env`:** `.gitignore` properly excludes `.env`, `.env.*`, `*.env`, `*.pem`, `*.key`, `uploads/`, `data/`, `chroma_data/`, `*.sqlite3`, `*.pdf`. `backend/.env` exists locally (containing `PROJECT_NAME`, `VERSION`, `API_V1_PREFIX`, `ENVIRONMENT`, `GEMINI_API_KEY`, `GEMINI_MODEL_NAME`, `DATABASE_URL`). `alembic.ini` contains no credentials.
- **Hardcoded Fallback Credential in Tests:** [conftest.py:65](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/tests/conftest.py#L65) and [test_safety_guard.py:13, 21, 28](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/tests/test_safety_guard.py#L13) contain a hardcoded local PostgreSQL password literal in source control.
- **Upload & Path Traversal Hardening:** Filenames stripped via `Path(raw_filename).name`; files saved solely as `{uuid4().hex}.pdf`; `get_document_path()`, `delete_document()`, and `_load_chunks()` enforce `.resolve().parent == expected_dir`.
- **SQL Injection:** All queries use SQLAlchemy 2.0 ORM and bound parameters; no dynamic SQL string interpolation in `app/`.
- **Prompt Injection Defense:** Retrieved PDF chunks are framed as `UNTRUSTED REFERENCE MATERIAL` with explicit instructions to ignore embedded directives; citation provenance is resolved strictly from backend `evidence_map`, never model output.
- **CORS:** Restricted to `CORS_ORIGINS` (`localhost:5173`, `127.0.0.1:5173`, `localhost:3000`) with `allow_methods=["*"]`, `allow_headers=["*"]`.
- **Security Limitations:**
  1. **No Authentication / Authorization:** Anyone with network access to `:8000` can read, upload, query, or delete all documents and conversations.
  2. **Silent SQLite Fallback:** Empty `DATABASE_URL` silently boots on ephemeral `sqlite:///:memory:` instead of failing fast.
  3. **`raw_msg` in Server Logs:** `answer_generation_service.py` logs upstream `raw_msg` / `details` on errors (safe from API key unless upstream echoes it, kept out of HTTP responses).

---

## 29. Performance and Scalability

### Confirmed Through Code Inspection
1. **Synchronous Blocking in Threadpool:** `process_document`, `index_document`, `search_documents`, and `ask_question` (including `time.sleep` retries up to 45s + optional 15s query rewriter) are synchronous `def` handlers executing in FastAPI's AnyIO threadpool (default 40 threads). High concurrency of slow Gemini/embedding calls can exhaust the threadpool.
2. **Synchronous Large PDF Processing & Embedding:** Uploading/processing/indexing blocks HTTP requests synchronously rather than using background workers (even though `TaskJobModel` exists in the DB schema!).
3. **Sequential Per-Doc ChromaDB Queries:** Multi-document retrieval executes `N` sequential `collection.query()` calls (`N = len(target_doc_ids)`), scaling linearly with attached document count.
4. **In-Process Model Memory:** `SentenceTransformer` (`all-MiniLM-L6-v2`) stays resident in the Uvicorn worker's RAM; multi-worker Uvicorn (`--workers > 1`) would duplicate model memory and risk concurrent `documents.json` write races (no cross-process file lock on `documents.json`).
5. **Frontend Re-renders & Unsynchronized Lists:** `DocumentLibrary` and `QuestionWorkspace` fetch `GET /api/documents` independently. `ConversationContext` passes a freshly constructed `contextValue` object literal on every render (no `useMemo`), causing all consumers to re-render on any context state change. `QuestionWorkspace.tsx` is a 1,693-line monolith mixing upload queue orchestration, question queue effects, search state, and UI.

### Requires Runtime Profiling
- Actual latency of `SentenceTransformer` CPU inference, ChromaDB HNSW query times at scale, and live Gemini TTFT/latency on production documents.

---

## 30. Testing Architecture

### Observed Test Suites & Execution Results (Executed Read-Only in This Session)

| Suite | Scope & Isolation | Observed Result |
|---|---|---|
| **Backend Offline Suite** (`pytest` ignoring `test_database.py`, `test_postgres_concurrency_locking.py`, `test_safety_guard.py`, and excluding `@real_model` via `pytest.ini`) | 22 test modules covering schemas, health, CORS, PyMuPDF/chunking, FakeEmbeddingService, ChromaDB (`tmp_path`), indexing, multi-doc retrieval, prompts/citations, `QueryRewriterService`, `AnswerGenerationService` (mocked Gemini + retry/timeout/fallback), `ConversationService` (SQLite `:memory:` + `PRAGMA foreign_keys=ON`), `/api/ask`, `/api/search`, `/api/conversations`, `/api/documents`, SHA-256 dedup, and 12-step E2E flow | **545 passed, 1 deselected** (`test_real_model_smoke.py`), 7 Starlette deprecation warnings (`HTTP_422_UNPROCESSABLE_ENTITY`, `HTTP_413_REQUEST_ENTITY_TOO_LARGE`). Duration: `258.14s` |
| **Backend Live-DB / Model Tests** (`test_database.py`, `test_postgres_concurrency_locking.py`, `test_safety_guard.py`, `test_real_model_smoke.py`) | Targets `vidyaai_test` PostgreSQL (`conftest.py` blocks `vidyaai` via `RuntimeError`) and real HuggingFace embedding model | **Not executed** in this audit (live external DB / model download) |
| **Frontend Vitest Suite** (`npm.cmd test` -> `vitest run` in `jsdom`) | 13 test files covering `apiClient`, `documentService`, `qaService`, `conversationService`, `ConversationContext`, `App`, `DocumentLibrary`, `ConversationSidebar`, `ConversationDocumentModal`, `MessageThread`, `ChatUpload`, `QuestionWorkspace`, `QuestionWorkspaceConversation` (all API calls mocked) | **12 test files passed, 1 failed; 110 tests passed, 1 failed** (`70.47s`) |

### Investigation of Previously Reported Failures
1. **Backend — `test_conversation_service.py::test_get_conversations_pagination_and_aggregate_counts`:**
   - **Current Status:** **PASSING** (all `46 passed` in `test_conversation_service.py`).
   - **Code Analysis:** Works because `attach_document` and `create_message` update `conversation.updated_at` on `c1` and `c2` after `c3` is created, and `get_conversations` orders by `(updated_at DESC, id ASC)`, placing `c1` and `c2` in the first page (`limit=2`). However, if timestamps ever tied identically, tie-breaking by `id ASC` could push `c1` onto page 2.
2. **Frontend — `QuestionWorkspaceConversation.test.tsx` (`renders active conversation title and message thread when session is active`):**
   - **Current Status:** **STILL FAILING** (`TestingLibraryElementError: Unable to find an element with the text: Neural Networks 101`).
   - **Root Cause Verified:** [QuestionWorkspaceConversation.test.tsx:126](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/qa/QuestionWorkspaceConversation.test.tsx#L126) asserts `screen.getByText('Neural Networks 101')` (`activeConversation.title`), but [QuestionWorkspace.tsx:957-978](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/components/qa/QuestionWorkspace.tsx#L957-L978) only renders the attached document count and `Manage Docs` button in its header toolbar—it never renders `activeConversation.title` in the workspace (the title is only rendered in `ConversationSidebar` and inside `ConversationDocumentModal` when opened).

---

## 31. Known Issues and Potential Defects

1. **Missing `logger` in `backend/app/api/documents.py` (Bug):** [documents.py:78](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/documents.py#L78) and [line 225](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/documents.py#L225) invoke `logger.warning(...)` / `logger.debug(...)`, but `logger` is never defined, causing `NameError` on exception paths.
2. **Stale Closure & `document_count` Drift in `ConversationContext.tsx` (Bugs):**
   - `submitTurn` ([line 774](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/context/ConversationContext.tsx#L774)) has `useCallback(..., [])` while reading `attachedDocuments` ([line 632](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/context/ConversationContext.tsx#L632))—`attachedDocuments` is always `[]` inside `submitTurn`.
   - `attachDocument` ([lines 478, 488](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/context/ConversationContext.tsx#L478-L488)) unconditionally increments `document_count + 1`, even when attaching an already-attached document (backend is idempotent, causing UI count drift).
3. **Failing Frontend Unit Test:** `QuestionWorkspaceConversation.test.tsx:126` fails because `QuestionWorkspace` does not display `activeConversation.title`.
4. **`RequestOptions.timeoutMs` Ignored:** Declared in [apiClient.ts:95](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/frontend/src/services/apiClient.ts#L95), never wired to an `AbortController`.
5. **Silent In-Memory SQLite Fallback:** If `DATABASE_URL` is empty in `.env`, [database.py:32](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/db/database.py#L32) silently boots on `sqlite:///:memory:`.
6. **`ask.py` General Tutor Zero-Doc Error Handling Gap:** Lines [324-350](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/ask.py#L324-L350) and [356-382](file:///c:/Users/Ayush/Desktop/CampusIQ/CampusIQ/backend/app/api/ask.py#L356-L382) only catch `SQLAlchemyError` around `persist_conversation_turn()`, omitting `ConversationNotFoundError` / `InvalidConversationDataError` (which are caught at lines 418-427).
7. **Section Citation Boundary Not Programmatically Enforced:** In `document_plus_explanation` mode, nothing strips `[S#]` brackets if Gemini accidentally places one inside `### Additional AI Explanation`.

---

## 32. Missing or Incomplete Functionality

- **Authentication & Multi-User Isolation:** Not implemented.
- **Handwritten / Scanned PDF OCR Pipeline:** Not integrated into the backend or frontend; Stage 3 TrOCR accuracy (`89.19%` strict CER) is currently unsuitable for production RAG ingestion.
- **Asynchronous Document Processing Queue:** `TaskJobModel` (`jobs` table) exists in PostgreSQL/Alembic, but background job execution and polling/SSE endpoints do not exist.
- **Document Viewer / Page Deep-Linking:** Citations show page numbers and 200-char excerpts, but there is no PDF viewer or page jump.
- **UI Refresh Sync Between Tabs:** Uploading/deleting in `DocumentLibrary` does not automatically invalidate `QuestionWorkspace`'s `documents` state until dropdown focus/reload.

---

## 33. Technical Debt

- **Dual Source of Truth (`documents.json` + PostgreSQL `documents`):** `DocumentService` and `RetrievalService` still treat `data/documents.json` as primary truth, requiring `document_sync_service.py` on startup and manual status sync in `api/documents.py` (risking drift under crashes or multi-worker setups).
- **Orphaned Legacy Artifacts:** Unused `backend/chroma_db/chroma.sqlite3`, unused `TaskJobModel`, unused `QuestionWorkspacePlaceholder.tsx` / `DocumentWorkspacePlaceholder.tsx`, unused `listAttachedDocuments` client function, and stale `CampusIQ` / `Gemini 3.8 Flash` branding strings.
- **Monolithic `QuestionWorkspace.tsx`:** 1,693 lines mixing two modes, upload queue state machine, question queue effect loop, and UI rendering.
- **Hardcoded Test Password Literal:** Local dev Postgres password appears in `conftest.py:65` and `test_safety_guard.py`.
- **Uncommitted Working Tree:** 8 modified files implementing Gemini reliability have not yet been committed on branch `test`.

---

## 34. Overall Architecture Assessment

The **core RAG and conversational backend** is well-structured, cleanly layered (Routers -> Services -> RAG primitives -> DB/VectorStore), and unusually disciplined about **data integrity and provenance**:
- Page-isolated chunking preserves exact page numbers.
- Deterministic chunk IDs with stale-vector pruning keep ChromaDB idempotent.
- Multi-document balanced quota + global fallback resolves document monopolization.
- Citations are resolved strictly from backend `SearchResultItem` metadata, never LLM hallucinations.
- `persist_conversation_turn()` uses PostgreSQL row-level locking (`with_for_update()`) and single-transaction commits to guarantee atomic `(user, assistant, citations)` persistence and prevent mid-flight attachment races (`409 Conflict`).
- The WIP Gemini reliability layer thoughtfully handles `HttpRetryOptions(attempts=1)` to prevent double-retrying, total timeout budget enforcement, `Retry-After` respect, and sanitized HTTP error mapping.

Its main architectural weaknesses are **split document persistence** (`documents.json` vs PostgreSQL), **synchronous blocking endpoints** for heavy CPU/network work, **frontend state complexity** in `QuestionWorkspace.tsx` / `ConversationContext.tsx`, and the **unfinished/unintegrated handwriting OCR R&D** in `ocr_benchmark/`.

---

## 35. Recommended Next Development Priorities

1. **Fix Immediate Confirmed Defects:** Add `import logging` / `logger` in `backend/app/api/documents.py`; fix `QuestionWorkspace` vs `QuestionWorkspaceConversation.test.tsx` (render active session title or update test expectation); fix `ConversationContext` `submitTurn` stale closure and idempotent `document_count` increment; remove hardcoded password fallback from `conftest.py` / `test_safety_guard.py`.
2. **Commit & Live-Verify Gemini Reliability WIP:** Review and commit the 8 modified files on `test`, and consider routing `QueryRewriterService` through a shared timeout/error-handling utility (or bounding combined rewriter + answer budget).
3. **Consolidate Document Metadata onto PostgreSQL:** Retire `data/documents.json` as runtime truth so `DocumentService`, `RetrievalService`, and `DocumentLibrary` read/write `DocumentModel` directly (displaying persisted `processing_status`/`indexing_status` across reloads).
4. **Refactor `QuestionWorkspace.tsx` & Wire Background Jobs:** Extract chat upload queue and question queue into dedicated custom hooks (`useChatUploadQueue`, `useQuestionQueue`), memoize `ConversationContext` value, and optionally wire `TaskJobModel` (`jobs`) for non-blocking PDF processing/indexing.
5. **OCR Roadmap (Keep Isolated):** Complete Stage 4 OCR improvements (aspect-ratio preserving letterbox scaling, domain LoRA/lexicon decoding, diagram rejection) in `ocr_benchmark/` and reach acceptable word/terminology accuracy before integrating an optional OCR extraction path behind `PDFExtractor`.

---

## Appendix: Phase M — System Architecture Diagrams

### Diagram 1: High-Level Architecture
```mermaid
flowchart LR
    Browser["React 19 Frontend (Vite :5173)"] -->|"fetch /api/*"| FastAPI["FastAPI Backend (:8000)"]
    FastAPI --> Services["Service Layer (Document, Retrieval, QueryRewriter, AnswerGen, Conversation)"]
    Services --> PG[("PostgreSQL (vidyaai)")]
    Services --> Chroma[("ChromaDB (data/chroma)")]
    Services --> Disk["File Storage (uploads/, data/chunks/, documents.json)"]
    Services --> Gemini["Google Gemini API (google-genai)"]
```

### Diagram 2: PDF Ingestion Architecture
```mermaid
flowchart TD
    UI["DocumentUploadZone / Chat Dropzone"] -->|"POST /api/documents/upload"| Upload["DocumentService.save_document()"]
    Upload -->|"Validate .pdf, %PDF-, <=10MiB, SHA-256"| Store["Write uploads/{id}.pdf + documents.json"]
    Store -->|"Check completed SHA-256 in PG"| Dedup{"Duplicate?"}
    Dedup -->|"Yes"| Reuse["Delete new file; return existing ID"]
    Dedup -->|"No"| PG1["Insert DocumentModel (pending)"]
    PG1 -->|"POST /api/documents/{id}/process"| Extract["PDFExtractor (PyMuPDF page-by-page)"]
    Extract --> Split["PageAwareChunker (1000 chars, 150 overlap)"]
    Split --> ChunkJSON["Atomic write data/chunks/{id}.json"]
    ChunkJSON --> PG2["Update PG processing_status=completed"]
    PG2 -->|"POST /api/documents/{id}/index"| Embed["EmbeddingService (all-MiniLM-L6-v2, 384d)"]
    Embed --> Chroma["VectorStoreService.upsert_vectors() + prune stale IDs"]
    Chroma --> PG3["Update PG indexing_status=completed"]
```

### Diagram 3: RAG Question-Answering Architecture
```mermaid
flowchart TD
    Q["POST /api/ask"] --> Fast{"Greeting / Ack / Farewell?"}
    Fast -->|"Yes"| FastResp["Deterministic Reply (0 RAG/LLM calls)"]
    Fast -->|"No"| Hist["Load Last 6 Turns from PostgreSQL"]
    Hist --> DocCheck{"Attached Docs == 0?"}
    DocCheck -->|"Yes & != general_tutor"| NoDocs["Persist & return no-docs message"]
    DocCheck -->|"Yes & == general_tutor"| PromptBuild
    DocCheck -->|"No (Docs > 0 or standalone)"| Rewrite["QueryRewriterService (last 4 turns -> Gemini)"]
    Rewrite -->|"Fallback to original on error"| EmbedQ["EmbeddingService.embed_query()"]
    EmbedQ --> Ret{"Single/All or Multi-Doc?"}
    Ret -->|"Multi-Doc"| Bal["Per-doc Chroma query + quota + global fallback"]
    Ret -->|"Single / All"| Single["Single Chroma query"]
    Bal --> EvCheck{"Chunks == 0 & != general_tutor?"}
    Single --> EvCheck
    EvCheck -->|"Yes"| Insuff["Short-circuit INSUFFICIENT_EVIDENCE_PHRASE"]
    EvCheck -->|"No"| PromptBuild["build_grounded_prompt() (Mode + Untrusted Delimiters + History)"]
    PromptBuild --> Gemini["AnswerGenerationService._invoke_with_retries() -> Gemini"]
    Gemini --> Cit["parse_citations() + clean_unsupported_citations()"]
    Cit --> Persist["ConversationService.persist_conversation_turn() (with_for_update)"]
    Persist --> Resp["200 AskResponse"]
```

### Diagram 4: Conversation Architecture
```mermaid
flowchart LR
    Sidebar["ConversationSidebar"] -->|"Select / Create / Rename / Delete"| Context["ConversationContext"]
    Modal["ConversationDocumentModal"] -->|"Attach / Detach"| Context
    Workspace["QuestionWorkspace"] -->|"submitTurn()"| Context
    Context -->|"/api/conversations/*"| ConvRouter["api/conversations.py -> ConversationService"]
    Context -->|"/api/ask"| AskRouter["api/ask.py"]
    ConvRouter --> PG[("PostgreSQL: conversations <-> conversation_documents <-> documents; conversations -> messages -> message_citations")]
    AskRouter -->|"Read history & attached docs + atomic turn commit"| PG
```

### Diagram 5: Gemini Reliability Architecture
```mermaid
flowchart TD
    Start["AnswerGenerationService._invoke_with_retries()"] --> Budget["Set deadline = now + GEMINI_TOTAL_TIMEOUT_SECONDS (45s)"]
    Budget --> LoopModel["For model in [primary] + (fallbacks if enabled)"]
    LoopModel --> LoopAtt["For attempt in 0..GEMINI_MAX_RETRIES (3)"]
    LoopAtt --> Rem{"remaining_s <= 0?"}
    Rem -->|"Yes"| Timeout["Raise last_error or GeminiTimeoutError (504)"]
    Rem -->|"No"| Call["generate_content(timeout=min(30s, remaining_s), retry_options=attempts:1)"]
    Call -->|"Success"| Done["Return response"]
    Call -->|"Exception"| Classify["_classify_gemini_exception()"]
    Classify -->|"Permanent (400/401/403/404/422/500)"| RaisePerm["Raise GeminiConfigurationError (503) or GeminiAPIError (502)"]
    Classify -->|"Transient (429/503/408/504/Timeout/HTTPError)"| CanRetry{"attempt < max_retries?"}
    CanRetry -->|"Yes"| Delay["Compute exp backoff + jitter, max(Retry-After)"]
    Delay --> Enough{"remaining_after_err - delay >= 0.25s?"}
    Enough -->|"No"| Abort["Raise mapped 429/503 (with Retry-After) or 504"]
    Enough -->|"Yes"| Sleep["sleep(delay) -> next attempt"]
    CanRetry -->|"No (retries exhausted)"| HasFB{"Fallback enabled & next model exists & remaining > 0.5s?"}
    HasFB -->|"Yes"| LoopModel
    HasFB -->|"No"| RaiseTrans["Raise 429 / 503 / 504 / 502"]
```

### Diagram 6: OCR Architecture (Experimental vs. Production Boundary)
```mermaid
flowchart LR
    subgraph Prod["Production VidyaAI Pipeline (Active)"]
        PDF["Uploaded PDF"] --> PyMuPDF["PDFExtractor (Digital Text Only)"]
        PyMuPDF -->|"Text > 0"| Chunker["PageAwareChunker -> Embeddings -> ChromaDB"]
        PyMuPDF -->|"Text == 0"| Reject["NoTextExtractedError (HTTP 422)"]
    end

    subgraph Exp["Experimental R&D (c:/Users/Ayush/Desktop/CampusIQ/ocr_benchmark - Isolated)"]
        RawImg["Handwritten Page Image"] --> S1["Stage 1: Sheet Crop + Skew + Line Suppression + Sauvola"]
        S1 --> S2["Stage 2: 12-Strip Projection + RANSAC + DP Seam Carving (100% line recall)"]
        S2 --> S3["Stage 3: Offline TrOCR-small-handwritten (89.19% strict CER - FAIL)"]
        Legacy["rag_evaluator.py / benchmark_runner.py (PP-OCRv4/v5 ONNX on synthetic PDFs)"]
    end

    S3 -.->|"Not yet connected (Future: return List[ExtractedPage])"| Chunker
```
