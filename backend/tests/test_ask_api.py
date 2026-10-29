"""API tests for POST /api/ask endpoint.

Verifies:
- Successful answer with citations and proper response schema.
- Empty retrieval / insufficient evidence behavior.
- Request validation for question, top_k bounds, and booleans.
- HTTP status mappings:
  - 404 for unknown document_id
  - 503 for unconfigured Gemini API key or model load failures
  - 504 for request timeouts
  - 429 for rate limit / quota exhaustion
  - 502 for upstream API or response errors
  - 500 for vector store or unexpected errors
- Error response sanitization (no credentials, stack traces, or internal secrets).
- Existing endpoints continue to function.
"""

from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.rag.embeddings import ModelLoadError
from app.rag.prompts import INSUFFICIENT_EVIDENCE_PHRASE
from app.rag.vectorstore import VectorStoreError
from app.schemas.answer import AskResponse, CitationItem
from app.services.answer_generation_service import (
    AnswerGenerationService,
    GeminiAPIError,
    GeminiConfigurationError,
    GeminiRateLimitError,
    GeminiResponseError,
    GeminiTimeoutError,
    get_answer_generation_service,
)
from app.services.document_service import DocumentNotFoundError
from app.services.retrieval_service import RetrievedDataValidationError


@pytest.fixture
def client():
    """Test client fixture with dependency overrides reset after each test."""
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 1. Successful Answering & Schemas
# ---------------------------------------------------------------------------


def test_ask_endpoint_successful_answer_with_citations(client):
    mock_service = MagicMock(spec=AnswerGenerationService)
    citation = CitationItem(
        source_id="S1",
        document_id="doc_os_notes",
        document_name="OS_Notes.pdf",
        page_number=3,
        chunk_id="chk_abc_123",
        excerpt="Semaphores are synchronization primitives used to control access.",
    )
    mock_service.generate_answer.return_value = AskResponse(
        question="What is a semaphore?",
        answer="A semaphore is a synchronization primitive [S1].",
        citations=[citation],
        retrieved_chunks_count=1,
        insufficient_evidence=False,
    )
    app.dependency_overrides[get_answer_generation_service] = lambda: mock_service

    payload = {"question": "What is a semaphore?", "top_k": 3}
    response = client.post("/api/ask", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["question"] == "What is a semaphore?"
    assert "A semaphore is a synchronization primitive [S1]." in data["answer"]
    assert data["retrieved_chunks_count"] == 1
    assert data["insufficient_evidence"] is False
    assert len(data["citations"]) == 1

    cit = data["citations"][0]
    assert cit["source_id"] == "S1"
    assert cit["document_id"] == "doc_os_notes"
    assert cit["document_name"] == "OS_Notes.pdf"
    assert cit["page_number"] == 3
    assert cit["chunk_id"] == "chk_abc_123"
    assert cit["excerpt"] == "Semaphores are synchronization primitives used to control access."


def test_ask_endpoint_empty_retrieval_insufficient_evidence(client):
    mock_service = MagicMock(spec=AnswerGenerationService)
    mock_service.generate_answer.return_value = AskResponse(
        question="What is obscure topic?",
        answer=INSUFFICIENT_EVIDENCE_PHRASE,
        citations=[],
        retrieved_chunks_count=0,
        insufficient_evidence=True,
    )
    app.dependency_overrides[get_answer_generation_service] = lambda: mock_service

    payload = {"question": "What is obscure topic?"}
    response = client.post("/api/ask", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["retrieved_chunks_count"] == 0
    assert data["citations"] == []
    assert data["insufficient_evidence"] is True
    assert data["answer"] == INSUFFICIENT_EVIDENCE_PHRASE


# ---------------------------------------------------------------------------
# 2. Input Validation (HTTP 422)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_question", ["", "   ", "   \t\n  "])
def test_ask_endpoint_validation_empty_or_whitespace_question(client, bad_question):
    response = client.post("/api/ask", json={"question": bad_question})
    assert response.status_code == 422


def test_ask_endpoint_validation_oversized_question(client):
    oversized = "q" * 1001
    response = client.post("/api/ask", json={"question": oversized})
    assert response.status_code == 422


@pytest.mark.parametrize("bad_top_k", [0, -1, 11, 100, True, False, "five"])
def test_ask_endpoint_validation_top_k_bounds_and_types(client, bad_top_k):
    response = client.post("/api/ask", json={"question": "Valid question?", "top_k": bad_top_k})
    assert response.status_code == 422


def test_ask_endpoint_validation_empty_document_id(client):
    response = client.post("/api/ask", json={"question": "Valid question?", "document_id": "   "})
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# 3. HTTP Error Mappings
# ---------------------------------------------------------------------------


def test_ask_endpoint_unknown_document_returns_404(client):
    mock_service = MagicMock(spec=AnswerGenerationService)
    mock_service.generate_answer.side_effect = DocumentNotFoundError("Document 'doc_missing' not found in manifest.")
    app.dependency_overrides[get_answer_generation_service] = lambda: mock_service

    response = client.post("/api/ask", json={"question": "Explain paging.", "document_id": "doc_missing"})
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_ask_endpoint_missing_gemini_key_returns_503(client):
    mock_service = MagicMock(spec=AnswerGenerationService)
    mock_service.generate_answer.side_effect = GeminiConfigurationError("Gemini API key is not configured.")
    app.dependency_overrides[get_answer_generation_service] = lambda: mock_service

    response = client.post("/api/ask", json={"question": "Explain kernels."})
    assert response.status_code == 503
    assert "not properly configured" in response.json()["detail"].lower()


def test_ask_endpoint_gemini_timeout_returns_504(client):
    mock_service = MagicMock(spec=AnswerGenerationService)
    mock_service.generate_answer.side_effect = GeminiTimeoutError("Request to Gemini service timed out.")
    app.dependency_overrides[get_answer_generation_service] = lambda: mock_service

    response = client.post("/api/ask", json={"question": "Explain CPU scheduling."})
    assert response.status_code == 504
    assert "timed out" in response.json()["detail"].lower()


def test_ask_endpoint_gemini_rate_limit_returns_429(client):
    mock_service = MagicMock(spec=AnswerGenerationService)
    mock_service.generate_answer.side_effect = GeminiRateLimitError("Gemini rate limit or quota exceeded.")
    app.dependency_overrides[get_answer_generation_service] = lambda: mock_service

    response = client.post("/api/ask", json={"question": "Explain memory management."})
    assert response.status_code == 429
    assert "rate limit or quota exceeded" in response.json()["detail"].lower()


def test_ask_endpoint_gemini_response_error_returns_502(client):
    mock_service = MagicMock(spec=AnswerGenerationService)
    mock_service.generate_answer.side_effect = GeminiResponseError("Gemini returned an empty response.")
    app.dependency_overrides[get_answer_generation_service] = lambda: mock_service

    response = client.post("/api/ask", json={"question": "Explain deadlocks."})
    assert response.status_code == 502
    assert "invalid or empty response" in response.json()["detail"].lower()


def test_ask_endpoint_gemini_api_error_returns_502(client):
    mock_service = MagicMock(spec=AnswerGenerationService)
    mock_service.generate_answer.side_effect = GeminiAPIError("Upstream API error.")
    app.dependency_overrides[get_answer_generation_service] = lambda: mock_service

    response = client.post("/api/ask", json={"question": "Explain thrashing."})
    assert response.status_code == 502
    assert "encountered an error" in response.json()["detail"].lower()


def test_ask_endpoint_upstream_503_returns_502(client):
    mock_service = MagicMock(spec=AnswerGenerationService)
    # Upstream 503 from Gemini maps to GeminiAPIError
    mock_service.generate_answer.side_effect = GeminiAPIError("Gemini API request failed.")
    app.dependency_overrides[get_answer_generation_service] = lambda: mock_service

    response = client.post("/api/ask", json={"question": "What is paging?"})
    assert response.status_code == 502
    assert response.json()["detail"] == "Upstream answer generation service encountered an error."


def test_ask_endpoint_model_load_failure_returns_503(client):
    mock_service = MagicMock(spec=AnswerGenerationService)
    mock_service.generate_answer.side_effect = ModelLoadError("Embedding model load failure")
    app.dependency_overrides[get_answer_generation_service] = lambda: mock_service

    response = client.post("/api/ask", json={"question": "Explain scheduling."})
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"].lower()


def test_ask_endpoint_vector_store_failure_returns_500(client):
    mock_service = MagicMock(spec=AnswerGenerationService)
    mock_service.generate_answer.side_effect = VectorStoreError("ChromaDB query failure")
    app.dependency_overrides[get_answer_generation_service] = lambda: mock_service

    response = client.post("/api/ask", json={"question": "Explain virtual memory."})
    assert response.status_code == 500
    assert "error occurred while retrieving" in response.json()["detail"].lower()


def test_ask_endpoint_corrupted_metadata_returns_500(client):
    mock_service = MagicMock(spec=AnswerGenerationService)
    mock_service.generate_answer.side_effect = RetrievedDataValidationError("Missing metadata fields")
    app.dependency_overrides[get_answer_generation_service] = lambda: mock_service

    response = client.post("/api/ask", json={"question": "Explain page tables."})
    assert response.status_code == 500
    assert "corrupted metadata" in response.json()["detail"].lower()


# ---------------------------------------------------------------------------
# 4. Error Sanitization & Detail Security
# ---------------------------------------------------------------------------


def test_ask_endpoint_unexpected_exception_returns_sanitized_500(client):
    mock_service = MagicMock(spec=AnswerGenerationService)
    # Simulate an unexpected internal exception with sensitive info
    mock_service.generate_answer.side_effect = RuntimeError(
        "Critical internal failure: db_pass='secret_pwd_998', gemini_key='AIzaSyFakeKey123'"
    )
    app.dependency_overrides[get_answer_generation_service] = lambda: mock_service

    response = client.post("/api/ask", json={"question": "Explain file systems."})
    assert response.status_code == 500

    detail = response.json()["detail"]
    assert detail == "An unexpected error occurred during answer generation."
    assert "secret_pwd" not in detail
    assert "AIzaSy" not in detail


# ---------------------------------------------------------------------------
# 5. Regression Check on Existing Endpoints
# ---------------------------------------------------------------------------


def test_existing_endpoints_continue_working(client):
    # Health endpoint
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    # Documents endpoint
    docs_resp = client.get("/api/documents")
    assert docs_resp.status_code == 200
    assert "documents" in docs_resp.json()

    # Search endpoint validation check
    search_resp = client.post("/api/search", json={"query": "   "})
    assert search_resp.status_code == 422
