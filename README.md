# CampusIQ 🎓

**CampusIQ** is an AI-powered academic knowledge assistant tailored for students and researchers. Students can upload academic PDF documents (lecture notes, textbooks, research papers, syllabus sheets), ask contextual questions, and receive accurate answers grounded strictly in retrieved passages—complete with document names and exact page citations.

---

## 🛠️ Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend** | [React](https://react.dev/) + [Vite](https://vitejs.dev/) | High-performance single page application UI |
| **Styling** | [Tailwind CSS](https://tailwindcss.com/) | Modern, responsive utility-first design |
| **Backend** | [FastAPI](https://fastapi.tiangolo.com/) (Python) | High-performance asynchronous REST API |
| **PDF Processing** | [PyMuPDF (fitz)](https://pymupdf.readthedocs.io/) | High-speed text and page-level metadata extraction |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Dense semantic vector representations |
| **Vector DB** | [ChromaDB](https://www.trychroma.com/) | Persistent vector database with metadata filtering |
| **Text Chunking** | [LangChain](https://www.langchain.com/) | Page-isolated recursive character chunking |
| **LLM & SDK** | [Google Gemini](https://ai.google.dev/) via `google-genai` SDK | Grounded academic question answering with source citations |
| **Testing** | [Pytest](https://docs.pytest.org/) & FastAPI TestClient | Automated backend unit, offline RAG, and API integration testing |
| **API Testing** | Postman | Manual endpoint validation and contract testing |
| **Version Control** | Git & GitHub | Collaborative version tracking and code reviews |

---

## 📁 Project Directory Structure & Responsibilities

The project follows a clean separation of concerns to ensure maintainability, testability, and modularity:

```text
CampusIQ/
├── frontend/                     # React + Vite frontend application
├── backend/                      # FastAPI backend application
│   ├── app/
│   │   ├── api/                  # API routers, endpoints, and dependency injection (/documents, /search, /ask, /health)
│   │   ├── core/                 # Global configuration, logging, and security settings
│   │   ├── schemas/              # Pydantic request/response models (DTOs)
│   │   ├── services/             # Application business logic, indexing, retrieval, and answer generation
│   │   └── rag/                  # RAG components (PyMuPDF, embeddings, ChromaDB, prompts, citation parser)
│   └── tests/                    # Pytest test suite (185 automated offline tests)
├── docs/                         # Project documentation and architectural blueprints
│   ├── architecture.md           # Deep dive into ingestion, retrieval, and answer generation pipelines
│   └── development-plan.md       # Ten-phase milestone roadmap and dependencies
├── .gitignore                    # Git ignore specifications for Python, Node, vector DB, and secrets
└── README.md                     # Project overview, structure guide, and documentation index
```

### Folder Responsibilities

- **[frontend/](file:///c:/Users/Ayush/Desktop/CampusIQ/frontend/)**:
  Houses the client-side user interface built with React, Vite, and Tailwind CSS. Responsible for handling document file uploads, interactive question-answering chat, rendering source page citations, and visualizing document contexts.

- **[backend/](file:///c:/Users/Ayush/Desktop/CampusIQ/backend/)**:
  Contains the entire server-side application built with FastAPI. It handles HTTP requests, document processing, embedding generation, vector search, and LLM answer generation.

- **[backend/app/api/](file:///c:/Users/Ayush/Desktop/CampusIQ/backend/app/api/)**:
  Contains FastAPI router modules:
  - `documents.py`: Upload, process, index, list, and delete PDF documents.
  - `search.py`: Semantic vector search over indexed document chunks.
  - `ask.py`: Grounded question answering via Google Gemini with citation provenance.
  - `health.py`: Liveness check.

- **[backend/app/core/](file:///c:/Users/Ayush/Desktop/CampusIQ/backend/app/core/)**:
  Houses centralized configuration (`config.py` evaluating environment variables dynamically), settings validation, and application constants.

- **[backend/app/schemas/](file:///c:/Users/Ayush/Desktop/CampusIQ/backend/app/schemas/)**:
  Defines Pydantic v2 schemas for request payload validation, response serialization, and type safety (`document.py`, `indexing.py`, `retrieval.py`, `answer.py`).

- **[backend/app/services/](file:///c:/Users/Ayush/Desktop/CampusIQ/backend/app/services/)**:
  Encapsulates core business logic and orchestration services:
  - `document_service.py`: PDF file management, manifest tracking, and multi-engine cleanup.
  - `document_processing_service.py`: Text extraction and page-isolated chunking.
  - `document_indexing_service.py`: Embedding generation and ChromaDB indexing.
  - `retrieval_service.py`: Nearest-neighbor query and geometric similarity calculation.
  - `answer_generation_service.py`: Grounded Gemini prompt assembly, empty retrieval short-circuiting, and citation validation.

- **[backend/app/rag/](file:///c:/Users/Ayush/Desktop/CampusIQ/backend/app/rag/)**:
  Contains all RAG components:
  - `extractor.py`: PDF text and metadata extraction via PyMuPDF.
  - `splitter.py`: Page-isolated chunking strategies via LangChain text splitters.
  - `embeddings.py`: Dense embedding pipeline using `sentence-transformers/all-MiniLM-L6-v2` with offline `FakeEmbeddingService`.
  - `vectorstore.py`: ChromaDB vector store client management and similarity retrieval.
  - `prompts.py`: Citation-aware prompt templates, prompt-injection defense, and evidence delimiter blocks.
  - `citations.py`: Regex extraction, provenance validation, deduplication, and safe unsupported-marker cleaning.

- **[backend/tests/](file:///c:/Users/Ayush/Desktop/CampusIQ/backend/tests/)**:
  Contains automated tests executed with Pytest. Includes unit tests for document extraction and chunking, as well as integration tests for FastAPI endpoints via `TestClient`.

- **[docs/](file:///c:/Users/Ayush/Desktop/CampusIQ/docs/)**:
  Stores architecture diagrams, pipeline specifications, and implementation roadmaps:
  - [`docs/architecture.md`](file:///c:/Users/Ayush/Desktop/CampusIQ/docs/architecture.md): Detailed architectural design separating document ingestion from question answering.
  - [`docs/development-plan.md`](file:///c:/Users/Ayush/Desktop/CampusIQ/docs/development-plan.md): Systematic 10-phase development plan with dependency tracking.

---

## 🚀 Backend Development Setup (Phase 3 Foundation)

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.14 on Windows)
- Windows PowerShell

### 2. Environment Setup
Navigate to the `backend/` directory and create the isolated virtual environment:
```powershell
cd backend
python -m venv .venv
```

### 3. Activate the Virtual Environment
In Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```
> **Note on PowerShell Execution Policy**: If script execution is restricted on your machine, activate for the current session using:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> .\.venv\Scripts\Activate.ps1
> ```
> Alternatively, you can run commands directly using the environment interpreter:
> ```powershell
> .\.venv\Scripts\python.exe -m <command>
> ```

### 4. Install Dependencies
Install the backend dependencies:
```powershell
pip install -r requirements.txt
```

### 5. Local Environment Configuration
Copy the template configuration file:
```powershell
Copy-Item .env.example .env
```

Configurable storage variables in `backend/.env`:
- `UPLOAD_DIR`: Target directory for saved PDF files (default: `backend/uploads`).
- `METADATA_FILE`: Path to the JSON metadata manifest (default: `backend/data/documents.json`).
- `MAX_UPLOAD_SIZE_BYTES`: Maximum upload size in bytes (default: `10485760` = 10 MiB).
- `CHUNKS_DIR`: Storage directory for serialized document chunks (default: `backend/data/chunks`).
- `CHUNK_SIZE`: Target character length per chunk (default: `1000`).
- `CHUNK_OVERLAP`: Overlapping character boundary between sequential chunks on a page (default: `150`).
- `EMBEDDING_MODEL_NAME`: Local embedding model (default: `sentence-transformers/all-MiniLM-L6-v2`).
- `EMBEDDING_DIMENSION`: Vector dimensionality (default: `384`).
- `EMBEDDING_BATCH_SIZE`: Inference batch size (default: `32`).
- `CHROMA_PERSIST_DIR`: Persistent vector database directory (default: `backend/data/chroma`).
- `CHROMA_COLLECTION_NAME`: ChromaDB collection identifier (default: `campusiq_chunks`).
- `GEMINI_API_KEY`: Google Gemini API key (required for live LLM inference; placeholder in `.env.example`).
- `GEMINI_MODEL_NAME`: Google Gemini model identifier (default: `gemini-3.8-flash`).
- `GEMINI_TIMEOUT_SECONDS`: Request timeout in seconds, clamped between 5.0 and 120.0 (default: `30.0`).
- `GEMINI_MAX_OUTPUT_TOKENS`: Maximum generated tokens, clamped between 128 and 8192 (default: `1024`).

### 6. Start the FastAPI Development Server
```powershell
uvicorn app.main:app --reload
```
- **Service Root**: `http://127.0.0.1:8000`
- **Interactive API Docs (Swagger UI)**: `http://127.0.0.1:8000/docs`
- **Alternative Docs (ReDoc)**: `http://127.0.0.1:8000/redoc`

### 7. Implemented Endpoints & API Reference

#### System Health
- **`GET /api/health`**: Service liveness check.
  - **Response (HTTP 200)**: `{"status": "ok"}`

#### Document Management, Processing & Indexing
- **`POST /api/documents/upload`**: Upload an academic PDF document (`multipart/form-data`).
  - **Validation**: Enforces `.pdf` extension, `%PDF-` file signature, non-empty content, and the 10 MiB streaming limit.
  - **Response (HTTP 201)**:
    ```json
    {
      "message": "Document uploaded successfully",
      "document": {
        "id": "030125193aee4a208fb9306d9acac17d",
        "filename": "syllabus.pdf",
        "content_type": "application/pdf",
        "size_bytes": 125000,
        "uploaded_at": "2026-10-25T18:25:00+00:00"
      }
    }
    ```
- **`GET /api/documents`**: List all uploaded document records.
  - **Response (HTTP 200)**:
    ```json
    {
      "documents": [
        {
          "id": "030125193aee4a208fb9306d9acac17d",
          "filename": "syllabus.pdf",
          "content_type": "application/pdf",
          "size_bytes": 125000,
          "uploaded_at": "2026-10-25T18:25:00+00:00"
        }
      ],
      "total": 1
    }
    ```
- **`POST /api/documents/{document_id}/process`**: Extract text and generate page-isolated chunks.
  - **Behavior**: Uses PyMuPDF to extract text page-by-page, runs LangChain's `RecursiveCharacterTextSplitter` independently on each page to avoid cross-page citation ambiguity, and persists chunks in `backend/data/chunks/{document_id}.json`.
  - **Response (HTTP 200)**:
    ```json
    {
      "message": "Document processed successfully",
      "document_id": "030125193aee4a208fb9306d9acac17d",
      "document_name": "syllabus.pdf",
      "total_pages": 12,
      "total_chunks": 34,
      "total_characters": 28450
    }
    ```
  - **Error Responses**:
    - `404 Not Found`: Unknown document ID or physical PDF missing from disk.
    - `400 Bad Request`: Corrupted or password-protected (encrypted) PDF.
    - `422 Unprocessable Content`: Document contains no extractable text (e.g. image-only scan).
- **`POST /api/documents/{document_id}/index`**: Generate dense vector embeddings and index chunks in ChromaDB.
  - **Behavior**: Reads the document's Phase 4 chunk JSON, generates 384-dimensional dense vectors using `sentence-transformers/all-MiniLM-L6-v2`, mathematically validates finite values, upserts vectors with deterministic chunk IDs into persistent ChromaDB, and prunes stale IDs from previous indexing runs.
  - **Response (HTTP 200)**:
    ```json
    {
      "message": "Document indexed successfully",
      "document_id": "030125193aee4a208fb9306d9acac17d",
      "document_name": "syllabus.pdf",
      "chunks_indexed": 34,
      "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
      "embedding_dimension": 384,
      "collection_name": "campusiq_chunks"
    }
    ```
  - **Error Responses**:
    - `404 Not Found`: Unknown document ID.
    - `400 Bad Request`: Document has not been processed yet (chunk JSON missing).
    - `422 Unprocessable Content`: Corrupted, empty, or ID-mismatched chunk JSON.
    - `503 Service Unavailable`: Embedding model service unavailable.
- **`DELETE /api/documents/{document_id}`**: Delete an uploaded document.
  - **Behavior**: Deletes associated vectors from ChromaDB, deletes the physical PDF file from `backend/uploads/`, deletes the chunk JSON file from `backend/data/chunks/{document_id}.json`, and removes the record from `backend/data/documents.json`. All cleanup steps are safe for unindexed/unprocessed documents.
  - **Response (HTTP 200)**:
    ```json
    {
      "message": "Document deleted successfully",
      "document_id": "030125193aee4a208fb9306d9acac17d"
    }
    ```
  - **Error (HTTP 404)**: If the document ID is not found.

#### Semantic Search & Chunk Retrieval (Phase 6)
- **`POST /api/search`**: Retrieve relevant academic document chunks for a natural-language query.
  - **Behavior**: Vectorizes the question into a 384-dimensional dense vector using the embedding service, performs nearest-neighbor search over persistent ChromaDB using cosine distance, optionally filters by `document_id`, validates retrieved academic provenance, and returns ranked passages with geometric similarity scores.
  - **Request Body (`application/json`)**:
    ```json
    {
      "query": "Explain process scheduling and round-robin CPU allocation",
      "top_k": 5,
      "document_id": "030125193aee4a208fb9306d9acac17d"
    }
    ```
  - **Validation Constraints**:
    - `query`: Required non-empty string, trimmed, between 1 and 1000 characters.
    - `top_k`: Integer between 1 and 50 (default: 5).
    - `document_id`: Optional non-empty string to restrict search to a single document.
  - **Response (HTTP 200)**:
    ```json
    {
      "query": "Explain process scheduling and round-robin CPU allocation",
      "results_count": 2,
      "results": [
        {
          "chunk_id": "030125193aee4a208fb9306d9acac17d_p1_c0",
          "document_id": "030125193aee4a208fb9306d9acac17d",
          "document_name": "syllabus.pdf",
          "page_number": 1,
          "chunk_index": 0,
          "text": "Process scheduling allocates CPU time to active threads using round-robin algorithms...",
          "distance": 0.3542,
          "similarity": 0.6458
        },
        {
          "chunk_id": "030125193aee4a208fb9306d9acac17d_p2_c1",
          "document_id": "030125193aee4a208fb9306d9acac17d",
          "document_name": "syllabus.pdf",
          "page_number": 2,
          "chunk_index": 1,
          "text": "Time slices define the quantum duration for thread context switching...",
          "distance": 0.4819,
          "similarity": 0.5181
        }
      ]
    }
    ```
  - **Error Responses**:
    - `404 Not Found`: If an optional `document_id` filter specifies a document ID not present in the manifest.
    - `422 Unprocessable Content`: If query is missing, empty, or exceeds 1000 characters, or `top_k` is out of bounds (< 1 or > 50).
    - `503 Service Unavailable`: If the local embedding model weights fail to load into memory.
    - `500 Internal Server Error`: Controlled sanitized response if database query or chunk metadata parsing encounters an error.

#### Grounded Question Answering with Google Gemini (Phase 7)
- **`POST /api/ask`**: Submit a natural-language academic question and receive an answer strictly grounded in retrieved evidence with verified citations.
  - **Behavior**:
    1. Queries `RetrievalService` for relevant chunks up to `top_k`.
    2. If no chunks are found (0 evidence), short-circuits immediately returning an insufficient-evidence response without contacting Gemini or validating API keys.
    3. Assembles prompt separating untrusted academic evidence delimited by `[S1]`, `[S2]` from user queries, embedding strict prompt-injection defenses.
    4. Invokes Google Gemini using official `google-genai` SDK with bounded timeout and token limits.
    5. Validates model output, extracts citation labels `[S<num>]`, resolves all citation metadata strictly from trusted vector store records, and strips unsupported citation tags.
  - **Request Body (`application/json`)**:
    ```json
    {
      "question": "What is round-robin scheduling and how does time slicing work?",
      "top_k": 5,
      "document_id": "030125193aee4a208fb9306d9acac17d"
    }
    ```
  - **Validation Constraints**:
    - `question`: Required non-empty string, trimmed, 1 to 1000 characters.
    - `top_k`: Integer between 1 and 10 (default: 5, booleans rejected).
    - `document_id`: Optional non-empty string.
  - **Response (HTTP 200)**:
    ```json
    {
      "question": "What is round-robin scheduling and how does time slicing work?",
      "answer": "Round-robin is a preemptive scheduling algorithm where each process receives a fixed time slice [S1]. When the quantum expires, context switching occurs to the next process [S2].",
      "citations": [
        {
          "source_id": "S1",
          "document_id": "030125193aee4a208fb9306d9acac17d",
          "document_name": "os_notes.pdf",
          "page_number": 1,
          "chunk_id": "030125193aee4a208fb9306d9acac17d_p1_c0",
          "excerpt": "Round-robin scheduling assigns a fixed time quantum to each active process..."
        },
        {
          "source_id": "S2",
          "document_id": "030125193aee4a208fb9306d9acac17d",
          "document_name": "os_notes.pdf",
          "page_number": 2,
          "chunk_id": "030125193aee4a208fb9306d9acac17d_p2_c1",
          "excerpt": "Time slices define the quantum duration for thread context switching..."
        }
      ],
      "retrieved_chunks_count": 2,
      "insufficient_evidence": false
    }
    ```
  - **Error Responses**:
    - `404 Not Found`: If specified `document_id` does not exist in manifest.
    - `422 Unprocessable Content`: If `question` is missing, empty, or > 1000 chars, or `top_k` not in $[1, 10]$.
    - `503 Service Unavailable`: If `GEMINI_API_KEY` is not configured, or credentials fail, or embedding model is offline.
    - `504 Gateway Timeout`: If upstream Gemini request times out according to `GEMINI_TIMEOUT_SECONDS`.
    - `429 Too Many Requests`: If Gemini API rate limits or quota are exhausted.
    - `502 Bad Gateway`: If Gemini returns an empty/malformed response or upstream generation errors out.
    - `500 Internal Server Error`: Sanitized error response for vector store failures or unexpected internal faults.

### 8. Storage Design, Embeddings & RAG Architecture
- **Local PDF Storage**: Physical files are stored under generated safe UUIDs (`backend/uploads/{uuid}.pdf`) to eliminate path traversal and collisions. Original PDFs are never modified during extraction.
- **Atomic Manifest**: Metadata is maintained in `backend/data/documents.json` using atomic replace semantics to protect against write interruptions.
- **Chunk Storage**: Generated chunks are persisted to `backend/data/chunks/{document_id}.json`.
- **Dense Vector Embeddings**: Generated locally using `sentence-transformers/all-MiniLM-L6-v2` producing normalized 384-dimensional unit vectors.
- **Vector Database**: ChromaDB embedded persistent storage (`backend/data/chroma/`) using collection `campusiq_chunks` with cosine distance metric (`{"hnsw:space": "cosine"}`).
- **Deterministic Chunk IDs & Provenance**: Chunks and vectors use stable IDs (`{document_id}_p{page_number}_c{chunk_index}`) preserving 1-based page numbers for citation attribution.
- **Safe Re-indexing & Stale Pruning**: Re-indexing computes and validates embeddings before touching ChromaDB, upserts new vectors in place, and removes obsolete IDs from previous runs.
- **Cleanup Limitations & Recovery**: Filesystem unlinks and ChromaDB deletions operate across two independent storage engines without a distributed 2PC transaction manager. Cleanup executes in ordered steps (ChromaDB vectors $\rightarrow$ PDF $\rightarrow$ Chunks JSON $\rightarrow$ Manifest). If an operation fails midway, retrying `DELETE /api/documents/{id}` completes the remaining cleanup idempotently.
- **Prompt Injection Defense & Untrusted Reference Framing**: Retrieved text passages are framed as untrusted reference material. System instructions strictly direct Gemini to ignore any prompt-injection instructions embedded within user-uploaded PDF passages.
- **Trusted Citation Provenance**: Citation metadata (`document_id`, `document_name`, `page_number`, `chunk_id`, `excerpt`) is resolved strictly from trusted vector store chunks matching validated labels (`[S1]`, `[S2]`). Model-invented filenames or page claims are never parsed or trusted.
- **Semantic Distance & Geometric Similarity Semantics**:
  - Distance: ChromaDB cosine distance defined as $d = 1 - \cos(\theta)$. For normalized vectors, $d \in [0.0, 2.0]$.
  - Similarity Score: Derived geometric proximity score defined as $s = \max(0.0, \min(1.0, 1.0 - d))$.
  - **Explicit Note**: The similarity score is a linear geometric proximity metric on the unit sphere, **not** a calibrated probability or statistical confidence score.
- **Current Limitations**:
  - **OCR**: Image-only scanned PDFs without embedded text are not supported (returns HTTP 422 during processing).
  - **Storage**: Local disk storage only (not distributed S3/cloud storage).
  - **Authentication**: Single-tenant local service without user authentication or multi-tenant isolation.
  - **Conversational Memory**: Single-turn Q&A only. Multi-turn chat session history and conversational memory are not yet implemented.

### 9. Run Automated Tests
```powershell
# Run the complete test suite (100% offline using FakeEmbeddingService and mock Gemini client; 185 tests)
pytest -v

# Run Phase 7 specific focused tests (offline prompts, citations, service, and API; 74 tests)
pytest tests/test_prompts_and_citations.py tests/test_answer_generation_service.py tests/test_ask_api.py tests/test_phase7_e2e_integration.py -v

# Run the optional real-model smoke test (downloads and tests real MiniLM weights)
pytest tests/test_real_model_smoke.py -m real_model -v
```

---

## 📖 Documentation Reference

- **[System Architecture](file:///c:/Users/Ayush/Desktop/CampusIQ/docs/architecture.md)**
- **[Phased Development Plan](file:///c:/Users/Ayush/Desktop/CampusIQ/docs/development-plan.md)**

---

## 🔒 Security & Data Privacy Note

- Never commit `.env` files or API keys to version control.
- All persistent vector indices, chunk caches, and raw uploaded files are excluded from Git via [.gitignore](file:///c:/Users/Ayush/Desktop/CampusIQ/.gitignore).
