"""Offline unit tests for AnswerGenerationService.

Verifies:
- Grounded answer generation and citation resolution.
- Propagation of question, top_k, and document_id parameters.
- Empty-retrieval short-circuiting without Gemini client initialization.
- Missing API key raises GeminiConfigurationError.
- Trusted retrieval provenance used for citations (model claims ignored).
- Unsupported citation markers rejected and sanitized.
- Empty/malformed response handling (GeminiResponseError).
- Timeout, rate-limit, and generic API error mappings.
- Retrieval error propagation (DocumentNotFoundError, RetrievalError).
- Insufficient evidence behavior when evidence is lacking or citations absent.
- Application of configured model, timeout, and max_output_tokens settings.
"""

from unittest.mock import MagicMock
import httpx
import pytest
from google.genai import errors, types

from app.core.config import Settings
from app.rag.embeddings import EmbeddingError
from app.rag.prompts import INSUFFICIENT_EVIDENCE_PHRASE
from app.rag.vectorstore import VectorStoreError
from app.schemas.answer import AskRequest
from app.schemas.conversation import ConversationTurn
from app.schemas.retrieval import SearchResponse, SearchResultItem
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
from app.services.query_rewriter_service import QueryRewriterService
from app.services.retrieval_service import RetrievalError, RetrievalService


# ---------------------------------------------------------------------------
# Test Helpers & Fixtures
# ---------------------------------------------------------------------------


def _create_mock_chunk(
    chunk_id: str = "chunk_1",
    document_id: str = "doc_1",
    document_name: str = "Operating_Systems.pdf",
    page_number: int = 1,
    chunk_index: int = 0,
    text: str = "Process scheduling algorithms determine CPU execution order.",
) -> SearchResultItem:
    return SearchResultItem(
        chunk_id=chunk_id,
        document_id=document_id,
        document_name=document_name,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        distance=0.15,
        similarity=0.85,
    )


class FakeGeminiResponse:
    def __init__(self, text: str = ""):
        self.text = text


class FakeGeminiClient:
    def __init__(self, response_text: str = "", side_effect: Exception = None):
        self.models = MagicMock()
        self.side_effect = side_effect
        self.response_text = response_text
        self.last_call_args = None

        def _generate(**kwargs):
            self.last_call_args = kwargs
            if self.side_effect:
                raise self.side_effect
            return FakeGeminiResponse(self.response_text)

        self.models.generate_content.side_effect = _generate


# ---------------------------------------------------------------------------
# 1. Successful Grounded Answers & Citations
# ---------------------------------------------------------------------------


def test_successful_grounded_answer_with_citations():
    chunk1 = _create_mock_chunk(chunk_id="c1", document_name="OS.pdf", page_number=5, text="Round-robin is preemptive.")
    chunk2 = _create_mock_chunk(chunk_id="c2", document_name="OS.pdf", page_number=8, text="FCFS is non-preemptive.")

    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Explain CPU scheduling.",
        results_count=2,
        results=[chunk1, chunk2],
    )

    fake_client = FakeGeminiClient(
        response_text="Round-robin uses time slices [S1], whereas FCFS executes jobs sequentially [S2]."
    )

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
    )

    req = AskRequest(question="Explain CPU scheduling.", top_k=2)
    resp = service.generate_answer(req)

    assert resp.question == "Explain CPU scheduling."
    assert "Round-robin uses time slices [S1]" in resp.answer
    assert resp.retrieved_chunks_count == 2
    assert resp.insufficient_evidence is False
    assert len(resp.citations) == 2

    assert resp.citations[0].source_id == "S1"
    assert resp.citations[0].document_name == "OS.pdf"
    assert resp.citations[0].page_number == 5
    assert resp.citations[0].chunk_id == "c1"
    assert resp.citations[0].excerpt == "Round-robin is preemptive."

    assert resp.citations[1].source_id == "S2"
    assert resp.citations[1].document_name == "OS.pdf"
    assert resp.citations[1].page_number == 8
    assert resp.citations[1].chunk_id == "c2"


# ---------------------------------------------------------------------------
# 2. Retrieval Parameters & Document Filtering
# ---------------------------------------------------------------------------


def test_retrieval_parameters_propagation():
    mock_retrieval = MagicMock(spec=RetrievalService)
    chunk = _create_mock_chunk()
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    fake_client = FakeGeminiClient(response_text="Answer based on [S1].")
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    req = AskRequest(question="What is virtual memory?", top_k=7, document_id="doc_os_notes")
    service.generate_answer(req)

    mock_retrieval.search.assert_called_once_with(
        query="What is virtual memory?",
        top_k=7,
        document_id="doc_os_notes",
    )


# ---------------------------------------------------------------------------
# 3. Empty Retrieval Short-Circuit
# ---------------------------------------------------------------------------


def test_empty_retrieval_short_circuits_without_gemini_call():
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(query="empty query", results_count=0, results=[])

    # No Gemini client or API key provided
    test_settings = Settings()
    test_settings.GEMINI_API_KEY = ""

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=None,
        app_settings=test_settings,
    )

    req = AskRequest(question="What is quantum computing?")
    resp = service.generate_answer(req)

    # Must return immediately without attempting to initialize Gemini client or validate key
    assert resp.question == "What is quantum computing?"
    assert resp.answer == INSUFFICIENT_EVIDENCE_PHRASE
    assert resp.citations == []
    assert resp.retrieved_chunks_count == 0
    assert resp.insufficient_evidence is True


# ---------------------------------------------------------------------------
# 4. Configuration & API Key Validation
# ---------------------------------------------------------------------------


def test_missing_api_key_raises_configuration_error_when_evidence_found():
    mock_retrieval = MagicMock(spec=RetrievalService)
    chunk = _create_mock_chunk()
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    test_settings = Settings()
    test_settings.GEMINI_API_KEY = ""  # Missing key

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=None,
        app_settings=test_settings,
    )

    req = AskRequest(question="Explain paging.")
    with pytest.raises(GeminiConfigurationError) as exc_info:
        service.generate_answer(req)

    assert "GEMINI_API_KEY" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 5. Provenance Integrity & Citation Filtering
# ---------------------------------------------------------------------------


def test_citation_metadata_derived_only_from_trusted_records():
    trusted_chunk = _create_mock_chunk(
        chunk_id="chunk_trusted_abc",
        document_id="doc_real_id",
        document_name="Genuine_Textbook.pdf",
        page_number=42,
        text="Real verified excerpt text.",
    )
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[trusted_chunk])

    # Gemini hallucinating its own metadata claims in the text
    fake_client = FakeGeminiClient(
        response_text="According to Fake_Book.pdf on page 999 [S1], computers work by magic."
    )
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    req = AskRequest(question="How do computers work?")
    resp = service.generate_answer(req)

    assert len(resp.citations) == 1
    cit = resp.citations[0]
    assert cit.document_id == "doc_real_id"
    assert cit.document_name == "Genuine_Textbook.pdf"
    assert cit.page_number == 42
    assert cit.chunk_id == "chunk_trusted_abc"
    assert cit.excerpt == "Real verified excerpt text."


def test_unknown_citations_rejected_and_cleaned():
    chunk = _create_mock_chunk(chunk_id="c1", text="Legitimate fact.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    fake_client = FakeGeminiClient(
        response_text="Fact 1 is grounded [S1], but fact 2 is hallucinated [S99]."
    )
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    req = AskRequest(question="Give facts.")
    resp = service.generate_answer(req)

    # Citations list only has S1
    assert len(resp.citations) == 1
    assert resp.citations[0].source_id == "S1"

    # [S99] cleaned from answer text, [S1] preserved
    assert "[S1]" in resp.answer
    assert "[S99]" not in resp.answer


# ---------------------------------------------------------------------------
# 6. Response Validation & Error Mappings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_response", ["", "   ", None])
def test_empty_or_whitespace_gemini_response_raises_response_error(bad_response):
    mock_retrieval = MagicMock(spec=RetrievalService)
    chunk = _create_mock_chunk()
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    fake_client = FakeGeminiClient(response_text=bad_response)
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    req = AskRequest(question="Explain concurrency.")
    with pytest.raises(GeminiResponseError) as exc_info:
        service.generate_answer(req)
    assert "empty or invalid" in str(exc_info.value).lower()


def test_gemini_timeout_error_mapping():
    mock_retrieval = MagicMock(spec=RetrievalService)
    chunk = _create_mock_chunk()
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    # 1. httpx.TimeoutException
    fake_client_1 = FakeGeminiClient(side_effect=httpx.ReadTimeout("Read timed out"))
    service_1 = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client_1)

    with pytest.raises(GeminiTimeoutError) as exc_1:
        service_1.generate_answer(AskRequest(question="Timeout test"))
    assert "timed out" in str(exc_1.value).lower()

    # 2. errors.APIError with code 504
    api_err = errors.APIError(code=504, response_json={"error": {"message": "Deadline exceeded", "status": "DEADLINE_EXCEEDED"}})
    fake_client_2 = FakeGeminiClient(side_effect=api_err)
    service_2 = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client_2)

    with pytest.raises(GeminiTimeoutError) as exc_2:
        service_2.generate_answer(AskRequest(question="Timeout test 2"))
    assert "timed out" in str(exc_2.value).lower()


def test_gemini_rate_limit_error_mapping():
    mock_retrieval = MagicMock(spec=RetrievalService)
    chunk = _create_mock_chunk()
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    quota_err = errors.APIError(code=429, response_json={"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}})
    fake_client = FakeGeminiClient(side_effect=quota_err)
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    with pytest.raises(GeminiRateLimitError) as exc_info:
        service.generate_answer(AskRequest(question="Rate limit test"))
    assert "rate limit or quota" in str(exc_info.value).lower()


def test_gemini_auth_failure_error_mapping():
    mock_retrieval = MagicMock(spec=RetrievalService)
    chunk = _create_mock_chunk()
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    auth_err = errors.APIError(code=403, response_json={"error": {"message": "API key not valid", "status": "API_KEY_INVALID"}})
    fake_client = FakeGeminiClient(side_effect=auth_err)
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    with pytest.raises(GeminiConfigurationError) as exc_info:
        service.generate_answer(AskRequest(question="Auth test"))
    assert "credentials" in str(exc_info.value).lower()


def test_generic_gemini_api_error_mapping():
    mock_retrieval = MagicMock(spec=RetrievalService)
    chunk = _create_mock_chunk()
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    server_err = errors.APIError(code=500, response_json={"error": {"message": "Internal error", "status": "INTERNAL"}})
    fake_client = FakeGeminiClient(side_effect=server_err)
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    with pytest.raises(GeminiAPIError) as exc_info:
        service.generate_answer(AskRequest(question="Generic error test"))
    assert "request failed" in str(exc_info.value).lower()


# ---------------------------------------------------------------------------
# 7. Retrieval Error Propagation
# ---------------------------------------------------------------------------


def test_retrieval_document_not_found_propagates():
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.side_effect = DocumentNotFoundError("Document 'nonexistent' not found")

    service = AnswerGenerationService(retrieval_service=mock_retrieval)

    with pytest.raises(DocumentNotFoundError):
        service.generate_answer(AskRequest(question="Q", document_id="nonexistent"))


def test_retrieval_vector_and_embedding_error_propagates():
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.side_effect = VectorStoreError("ChromaDB disk error")

    service = AnswerGenerationService(retrieval_service=mock_retrieval)

    with pytest.raises(VectorStoreError):
        service.generate_answer(AskRequest(question="Q"))


# ---------------------------------------------------------------------------
# 8. Insufficient Evidence Detection
# ---------------------------------------------------------------------------


def test_insufficient_evidence_when_gemini_declares_phrase():
    chunk = _create_mock_chunk(text="Passage about biology.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    fake_client = FakeGeminiClient(response_text="The available academic evidence is insufficient to answer this question.")
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    resp = service.generate_answer(AskRequest(question="What is Newton's second law?"))
    assert resp.insufficient_evidence is True
    assert resp.citations == []


def test_insufficient_evidence_when_no_citations_produced():
    chunk = _create_mock_chunk(text="Passage about biology.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    # Model gives an answer but cites nothing
    fake_client = FakeGeminiClient(response_text="Computers use electricity to function.")
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    resp = service.generate_answer(AskRequest(question="How do computers work?"))
    assert resp.insufficient_evidence is True
    assert resp.citations == []


# ---------------------------------------------------------------------------
# 9. Configuration Application to Gemini Client
# ---------------------------------------------------------------------------


def test_configured_model_and_parameters_applied():
    chunk = _create_mock_chunk()
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    test_settings = Settings()
    test_settings.GEMINI_MODEL_NAME = "gemini-3.8-flash-test"
    test_settings.GEMINI_MAX_OUTPUT_TOKENS = 512
    test_settings.GEMINI_TIMEOUT_SECONDS = 15.0

    fake_client = FakeGeminiClient(response_text="Grounded answer [S1].")
    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        app_settings=test_settings,
    )

    service.generate_answer(AskRequest(question="Test parameters"))

    call_args = fake_client.last_call_args
    assert call_args["model"] == "gemini-3.8-flash-test"
    assert call_args["config"].max_output_tokens == 512
    assert call_args["config"].http_options.timeout == 15000
    assert "CampusIQ" in call_args["config"].system_instruction
    retry_opts = call_args["config"].http_options.retry_options
    assert retry_opts is not None
    assert retry_opts.attempts == 2
    assert retry_opts.http_status_codes == [503, 504]
    assert retry_opts.initial_delay == 1.0


def test_retry_options_configuration():
    retry_opts = AnswerGenerationService.get_retry_options()
    assert retry_opts.attempts == 2
    assert retry_opts.initial_delay == 1.0
    assert retry_opts.max_delay == 2.0
    assert retry_opts.http_status_codes == [503, 504]


def test_retry_behavior_on_transient_503_and_non_retryable_codes():
    import tenacity
    from google.genai import _api_client

    retry_opts = AnswerGenerationService.get_retry_options()
    # Use zero delay in unit tests for instant deterministic execution
    fast_retry_opts = retry_opts.model_copy(update={"initial_delay": 0.001, "max_delay": 0.002})
    retry_kwargs = _api_client.retry_args(fast_retry_opts)
    retrying = tenacity.Retrying(**retry_kwargs)

    # 1. Transient 503 is retried (attempt 1 raises 503, attempt 2 succeeds)
    calls_503 = 0
    def transient_503_fn():
        nonlocal calls_503
        calls_503 += 1
        if calls_503 == 1:
            raise errors.APIError(code=503, response_json={"error": {"message": "Service Unavailable", "status": "UNAVAILABLE"}})
        return "success"

    result = retrying(transient_503_fn)
    assert result == "success"
    assert calls_503 == 2

    # 2. Transient 504 is also retried (attempt 1 raises 504, attempt 2 succeeds)
    calls_504 = 0
    def transient_504_fn():
        nonlocal calls_504
        calls_504 += 1
        if calls_504 == 1:
            raise errors.APIError(code=504, response_json={"error": {"message": "Deadline Exceeded", "status": "DEADLINE_EXCEEDED"}})
        return "success"

    result_504 = retrying(transient_504_fn)
    assert result_504 == "success"
    assert calls_504 == 2

    # 3. Non-retryable codes (401, 403, 404, 429, 500) are NOT retried
    for non_retryable_code in [401, 403, 404, 429, 500]:
        calls = 0
        def fail_fn(c=non_retryable_code):
            nonlocal calls
            calls += 1
            raise errors.APIError(code=c, response_json={"error": {"message": f"Error {c}"}})

        with pytest.raises(errors.APIError) as exc_info:
            retrying(fail_fn)
        assert exc_info.value.code == non_retryable_code
        assert calls == 1  # Exactly 1 call, zero retries


def test_gemini_503_service_unavailable_error_mapping():
    mock_retrieval = MagicMock(spec=RetrievalService)
    chunk = _create_mock_chunk()
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    unavailable_err = errors.APIError(
        code=503,
        response_json={"error": {"message": "The service is currently unavailable", "status": "UNAVAILABLE"}}
    )
    fake_client = FakeGeminiClient(side_effect=unavailable_err)
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    with pytest.raises(GeminiAPIError) as exc_info:
        service.generate_answer(AskRequest(question="503 test"))
    assert "unavailable" in str(exc_info.value).lower() or "request failed" in str(exc_info.value).lower()


def test_default_gemini_model_configuration(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL_NAME", raising=False)
    custom_settings = Settings()
    assert custom_settings.GEMINI_MODEL_NAME == "gemini-3.5-flash-lite"


def test_get_answer_generation_service_provider():
    svc1 = get_answer_generation_service()
    svc2 = get_answer_generation_service()
    assert isinstance(svc1, AnswerGenerationService)
    assert svc1 is svc2


# ---------------------------------------------------------------------------
# Answer Modes Tests (Stage 2)
# ---------------------------------------------------------------------------


def test_generate_answer_default_answer_mode_is_document_plus_explanation():
    chunk = _create_mock_chunk(chunk_id="c1", text="Heaps are complete binary trees.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    response_text = (
        "### Document Evidence\n"
        "A heap is a complete binary tree satisfying the heap property [S1].\n\n"
        "### Additional AI Explanation\n"
        "Think of a heap like a hierarchy where the root always holds the highest (or lowest) priority item."
    )
    fake_client = FakeGeminiClient(response_text=response_text)
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    req = AskRequest(question="What is a heap?")
    resp = service.generate_answer(req)

    assert resp.answer_mode == "document_plus_explanation"
    assert "### Document Evidence" in resp.answer
    assert "### Additional AI Explanation" in resp.answer
    assert len(resp.citations) == 1
    assert resp.citations[0].source_id == "S1"
    assert resp.insufficient_evidence is False


def test_strict_document_mode_grounded_citations():
    chunk = _create_mock_chunk(chunk_id="c1", text="QuickSort has O(n log n) average time complexity.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    fake_client = FakeGeminiClient(response_text="QuickSort average complexity is O(n log n) [S1].")
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    req = AskRequest(question="What is QuickSort complexity?", answer_mode="strict_document")
    resp = service.generate_answer(req)

    assert resp.answer_mode == "strict_document"
    assert "QuickSort average complexity is O(n log n) [S1]." in resp.answer
    assert len(resp.citations) == 1
    assert resp.citations[0].source_id == "S1"
    assert resp.insufficient_evidence is False


def test_strict_document_mode_refuses_unsupported_answers():
    chunk = _create_mock_chunk(chunk_id="c1", text="Topic A details.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    fake_client = FakeGeminiClient(response_text=INSUFFICIENT_EVIDENCE_PHRASE)
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    req = AskRequest(question="What is topic B?", answer_mode="strict_document")
    resp = service.generate_answer(req)

    assert resp.answer_mode == "strict_document"
    assert resp.insufficient_evidence is True
    assert resp.citations == []


def test_document_plus_explanation_separates_grounded_and_supplementary_content():
    chunk = _create_mock_chunk(chunk_id="c1", text="Dijkstra uses a priority queue.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    response_text = (
        "### Document Evidence\n"
        "Dijkstra's algorithm relies on a min-priority queue to select the next unvisited vertex [S1].\n\n"
        "### Additional AI Explanation\n"
        "To visualize this, imagine searching for the quickest road route by exploring all intersections."
    )
    fake_client = FakeGeminiClient(response_text=response_text)
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    req = AskRequest(question="How does Dijkstra work?", answer_mode="document_plus_explanation")
    resp = service.generate_answer(req)

    assert resp.answer_mode == "document_plus_explanation"
    assert "### Document Evidence" in resp.answer
    assert "### Additional AI Explanation" in resp.answer
    assert len(resp.citations) == 1
    assert resp.citations[0].source_id == "S1"
    assert resp.insufficient_evidence is False


def test_document_plus_explanation_insufficient_document_evidence_flag():
    chunk = _create_mock_chunk(chunk_id="c1", text="Unrelated text about operating systems.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    response_text = (
        "### Document Evidence\n"
        "The available academic documents do not contain direct evidence for this question.\n\n"
        "### Additional AI Explanation\n"
        "Quantum computing harnesses superposition and entanglement to perform calculations."
    )
    fake_client = FakeGeminiClient(response_text=response_text)
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    req = AskRequest(question="What is quantum computing?", answer_mode="document_plus_explanation")
    resp = service.generate_answer(req)

    assert resp.answer_mode == "document_plus_explanation"
    assert resp.insufficient_evidence is True
    assert resp.citations == []
    assert "Quantum computing harnesses superposition" in resp.answer


def test_general_tutor_mode_works_without_documents_and_no_fabricated_citations():
    mock_retrieval = MagicMock(spec=RetrievalService)

    response_text = (
        "Recursion is a programming technique where a function calls itself to solve a smaller instance "
        "of the same problem. A base case is required to prevent infinite loops."
    )
    fake_client = FakeGeminiClient(response_text=response_text)
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    req = AskRequest(question="Explain recursion.", answer_mode="general_tutor")
    resp = service.generate_answer(req)

    # Must NOT call retrieval search when no documents are targeted
    mock_retrieval.search.assert_not_called()
    assert resp.answer_mode == "general_tutor"
    assert resp.retrieved_chunks_count == 0
    assert resp.citations == []
    assert resp.insufficient_evidence is False
    assert "Recursion is a programming technique" in resp.answer


def test_general_tutor_mode_with_attached_documents_uses_and_cites_them():
    chunk = _create_mock_chunk(chunk_id="c1", text="Page replacement algorithms include FIFO, LRU, and Optimal.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(query="q", results_count=1, results=[chunk])

    response_text = (
        "As covered in your course notes, the primary page replacement algorithms are FIFO, LRU, and Optimal [S1]. "
        "From a conceptual standpoint, LRU approximates optimal page replacement by tracking access recency."
    )
    fake_client = FakeGeminiClient(response_text=response_text)
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    req = AskRequest(
        question="What are page replacement algorithms?",
        document_ids=["doc_1"],
        answer_mode="general_tutor",
    )
    resp = service.generate_answer(req)

    mock_retrieval.search.assert_called_once()
    assert resp.answer_mode == "general_tutor"
    assert resp.retrieved_chunks_count == 1
    assert len(resp.citations) == 1
    assert resp.citations[0].source_id == "S1"
    assert resp.insufficient_evidence is False


# ---------------------------------------------------------------------------
# Phase 4.1: Conversation History Integration Tests
# ---------------------------------------------------------------------------


def test_generate_answer_accepts_conversation_history_without_altering_retrieval_or_prompt():
    """Phase 4.1: generate_answer accepts conversation_history without modifying prompt or retrieval."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Deadlock requires mutual exclusion, hold and wait, no preemption, circular wait.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Explain deadlock conditions.",
        results_count=1,
        results=[chunk],
    )

    response_text = "The four Coffman conditions for deadlock are mutual exclusion, hold and wait, no preemption, and circular wait [S1]."
    fake_client = FakeGeminiClient(response_text=response_text)
    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "Explain deadlock conditions."
    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )

    history = [
        ConversationTurn(role="user", content="What are processes?"),
        ConversationTurn(role="assistant", content="A process is a program in execution."),
        ConversationTurn(role="user", content="What happens when they conflict?"),
        ConversationTurn(role="assistant", content="They can enter deadlock."),
    ]

    req = AskRequest(
        question="Explain deadlock conditions.",
        document_ids=["doc_1"],
    )

    # Call with conversation_history
    resp = service.generate_answer(req, conversation_history=history)

    # Retrieval should be called with query from rewriter
    mock_rewriter.rewrite_query.assert_called_once_with(
        question="Explain deadlock conditions.",
        conversation_history=history,
    )
    mock_retrieval.search.assert_called_once()
    assert mock_retrieval.search.call_args.kwargs["query"] == "Explain deadlock conditions."

    # Phase 4.3: Gemini prompt contents now include conversation history in dialogue context
    last_call = fake_client.last_call_args
    prompt_contents = last_call["contents"]
    assert "=== CONVERSATION DIALOGUE CONTEXT ===" in prompt_contents
    assert "What are processes?" in prompt_contents
    assert "A process is a program in execution." in prompt_contents
    assert "Explain deadlock conditions." in prompt_contents

    # Citations and answer should be normal
    assert len(resp.citations) == 1
    assert resp.citations[0].source_id == "S1"
    assert "Coffman conditions" in resp.answer


def test_generate_answer_single_argument_backward_compatibility():
    """Phase 4.1: generate_answer(request) remains fully backward-compatible when called with 1 argument."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Thread pools avoid thread creation overhead.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="What are thread pools?",
        results_count=1,
        results=[chunk],
    )

    fake_client = FakeGeminiClient(response_text="Thread pools manage worker threads [S1].")
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    req = AskRequest(question="What are thread pools?", document_ids=["doc_1"])
    # Single-argument call
    resp = service.generate_answer(req)
    assert resp.answer == "Thread pools manage worker threads [S1]."
    assert len(resp.citations) == 1


def test_generate_answer_safe_logging_does_not_leak_message_content(caplog):
    """Phase 4.1: safe logging logs only history turn count, never message text."""
    import logging

    chunk = _create_mock_chunk(chunk_id="c1", text="Some text.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Q",
        results_count=1,
        results=[chunk],
    )

    fake_client = FakeGeminiClient(response_text="Answer [S1].")
    service = AnswerGenerationService(retrieval_service=mock_retrieval, gemini_client=fake_client)

    history = [
        ConversationTurn(role="user", content="SECRET_CONFIDENTIAL_USER_QUERY"),
        ConversationTurn(role="assistant", content="SECRET_CONFIDENTIAL_ASSISTANT_REPLY"),
    ]

    req = AskRequest(question="Q", document_ids=["doc_1"])

    with caplog.at_level(logging.DEBUG):
        service.generate_answer(req, conversation_history=history)

    # Entire log output must NOT contain secret message text
    full_log = caplog.text
    assert "SECRET_CONFIDENTIAL_USER_QUERY" not in full_log
    assert "SECRET_CONFIDENTIAL_ASSISTANT_REPLY" not in full_log
    # Count of 2 should be logged
    assert "2 conversation turns" in full_log


# ---------------------------------------------------------------------------
# Phase 4.2: Contextual Query Rewriter Integration Tests
# ---------------------------------------------------------------------------


def test_phase4_2_rewritten_query_is_passed_to_retrieval():
    """Phase 4.2: Rewritten standalone query is passed to retrieval_service.search()."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Deadlock prevention invalidates one of Coffman conditions.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="What are deadlock prevention strategies?",
        results_count=1,
        results=[chunk],
    )
    fake_client = FakeGeminiClient(response_text="Deadlock prevention eliminates deadlock conditions [S1].")

    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "What are deadlock prevention strategies?"

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )

    history = [
        ConversationTurn(role="user", content="What is deadlock?"),
        ConversationTurn(role="assistant", content="A deadlock is a situation where processes block each other."),
    ]
    req = AskRequest(question="How do we prevent it?", document_ids=["doc_1"])

    resp = service.generate_answer(req, conversation_history=history)

    # 1. Rewriter was called with original question and history
    mock_rewriter.rewrite_query.assert_called_once_with(
        question="How do we prevent it?",
        conversation_history=history,
    )
    # 2. Retrieval was called with rewritten query
    mock_retrieval.search.assert_called_once()
    assert mock_retrieval.search.call_args.kwargs["query"] == "What are deadlock prevention strategies?"


def test_phase4_2_original_question_passed_to_grounded_prompt():
    """Phase 4.2: Grounded prompt construction still receives original student question."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Deadlock prevention strategies.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="What are deadlock prevention strategies?",
        results_count=1,
        results=[chunk],
    )
    fake_client = FakeGeminiClient(response_text="Prevention avoids deadlocks [S1].")

    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "What are deadlock prevention strategies?"

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )

    history = [
        ConversationTurn(role="user", content="What is deadlock?"),
        ConversationTurn(role="assistant", content="A deadlock is a block."),
    ]
    req = AskRequest(question="How do we prevent it?", document_ids=["doc_1"])

    resp = service.generate_answer(req, conversation_history=history)

    # Gemini generation prompt must contain the original student question, not the rewritten query
    last_call = fake_client.last_call_args
    prompt_contents = last_call["contents"]
    assert "How do we prevent it?" in prompt_contents


def test_phase4_2_original_question_remains_in_ask_response():
    """Phase 4.2: AskResponse.question retains original student question."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Prevention info.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="What are deadlock prevention strategies?",
        results_count=1,
        results=[chunk],
    )
    fake_client = FakeGeminiClient(response_text="Answer text [S1].")

    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "What are deadlock prevention strategies?"

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )

    history = [
        ConversationTurn(role="user", content="What is deadlock?"),
        ConversationTurn(role="assistant", content="A deadlock."),
    ]
    req = AskRequest(question="How do we prevent it?", document_ids=["doc_1"])

    resp = service.generate_answer(req, conversation_history=history)

    assert resp.question == "How do we prevent it?"


def test_phase4_2_empty_history_uses_original_question_without_gemini_call():
    """Phase 4.2: Empty conversation history uses original question without Gemini rewriting."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Virtual memory uses paging.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="What is virtual memory?",
        results_count=1,
        results=[chunk],
    )
    fake_client = FakeGeminiClient(response_text="Virtual memory uses paging [S1].")

    # Use real QueryRewriterService backed by fake_client
    real_rewriter = QueryRewriterService(gemini_client=fake_client)
    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=real_rewriter,
    )

    req = AskRequest(question="What is virtual memory?", document_ids=["doc_1"])

    # Call with empty history
    resp = service.generate_answer(req, conversation_history=[])

    # Retrieval receives original question
    assert mock_retrieval.search.call_args.kwargs["query"] == "What is virtual memory?"
    # Only 1 Gemini call occurred (for answer generation, 0 for rewriting)
    assert fake_client.models.generate_content.call_count == 1


def test_phase4_2_standalone_request_behavior_remains_unchanged():
    """Phase 4.2: Standalone request (no history) functions identically."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Semaphores are synchronization primitives.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="What is a semaphore?",
        results_count=1,
        results=[chunk],
    )
    fake_client = FakeGeminiClient(response_text="A semaphore is a sync primitive [S1].")
    real_rewriter = QueryRewriterService(gemini_client=fake_client)

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=real_rewriter,
    )

    req = AskRequest(question="What is a semaphore?", document_ids=["doc_1"])
    resp = service.generate_answer(req)  # Single argument

    assert resp.question == "What is a semaphore?"
    assert mock_retrieval.search.call_args.kwargs["query"] == "What is a semaphore?"
    assert fake_client.models.generate_content.call_count == 1


def test_phase4_2_multi_document_ids_preserved_during_rewriting():
    """Phase 4.2: Multiple document_ids scoping is preserved through rewriting."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Multi doc evidence.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Rewritten multi-doc query",
        results_count=1,
        results=[chunk],
    )
    fake_client = FakeGeminiClient(response_text="Multi doc answer [S1].")

    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "Rewritten multi-doc query"

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )

    history = [ConversationTurn(role="user", content="Intro")]
    req = AskRequest(
        question="Tell me more",
        document_ids=["doc_1", "doc_2", "doc_3"],
        top_k=5,
    )

    resp = service.generate_answer(req, conversation_history=history)

    mock_retrieval.search.assert_called_once_with(
        query="Rewritten multi-doc query",
        top_k=5,
        document_ids=["doc_1", "doc_2", "doc_3"],
    )
    assert resp.question == "Tell me more"


@pytest.mark.parametrize("mode", ["strict_document", "document_plus_explanation", "general_tutor"])
def test_phase4_2_all_answer_modes_remain_functional(mode):
    """Phase 4.2: All answer modes operate correctly with query rewriting."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Mode evidence text.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Rewritten mode query",
        results_count=1,
        results=[chunk],
    )
    fake_client = FakeGeminiClient(response_text="Mode response [S1].")

    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "Rewritten mode query"

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )

    history = [ConversationTurn(role="user", content="Turn 1")]
    req = AskRequest(
        question="Follow up question",
        document_ids=["doc_1"],
        answer_mode=mode,
    )

    resp = service.generate_answer(req, conversation_history=history)

    assert resp.answer_mode == mode
    assert resp.question == "Follow up question"
    mock_rewriter.rewrite_query.assert_called_once()
    mock_retrieval.search.assert_called_once_with(
        query="Rewritten mode query",
        top_k=req.top_k,
        document_id="doc_1",
    )


def test_phase4_2_rewriter_failure_falls_back_to_original_question():
    """Phase 4.2: Rewriter failure/fallback ensures retrieval uses original question."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Fallback evidence.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Original question on fallback",
        results_count=1,
        results=[chunk],
    )
    fake_client = FakeGeminiClient(response_text="Fallback answer [S1].")

    # Rewriter simulates fallback behavior (returns original question when API fails)
    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "Original question on fallback"

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )

    history = [ConversationTurn(role="user", content="Previous")]
    req = AskRequest(question="Original question on fallback", document_ids=["doc_1"])

    resp = service.generate_answer(req, conversation_history=history)

    assert mock_retrieval.search.call_args.kwargs["query"] == "Original question on fallback"
    assert resp.question == "Original question on fallback"


# ---------------------------------------------------------------------------
# Phase 4.3: Conversational Prompt Integration Service Tests
# ---------------------------------------------------------------------------


def test_phase4_3_conversation_history_reaches_gemini_prompt():
    """Phase 4.3: Conversation history passed to generate_answer() reaches Gemini prompt."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Demand paging brings pages into memory on reference.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="What is demand paging?",
        results_count=1,
        results=[chunk],
    )
    fake_client = FakeGeminiClient(response_text="Demand paging brings pages on demand [S1].")
    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "What is demand paging?"

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )

    history = [
        ConversationTurn(role="user", content="What is virtual memory?"),
        ConversationTurn(role="assistant", content="Virtual memory provides memory isolation."),
    ]
    req = AskRequest(question="How does paging relate to it?", document_ids=["doc_1"])

    resp = service.generate_answer(req, conversation_history=history)

    assert resp.question == "How does paging relate to it?"
    assert len(resp.citations) == 1
    assert resp.citations[0].source_id == "S1"

    prompt = fake_client.last_call_args["contents"]
    # Verify dialogue context contains history
    assert "=== CONVERSATION DIALOGUE CONTEXT ===" in prompt
    assert "User: What is virtual memory?" in prompt
    assert "Assistant: Virtual memory provides memory isolation." in prompt
    # Verify current question is in dedicated section
    assert "=== USER QUESTION ===" in prompt
    assert "How does paging relate to it?" in prompt
    # Verify grounding rules are present
    assert "Never generate citations from conversation history." in prompt


def test_phase4_3_empty_history_remains_backward_compatible():
    """Phase 4.3: Empty history produces prompt without dialogue context block."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Thread synchronization.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="What is a mutex?",
        results_count=1,
        results=[chunk],
    )
    fake_client = FakeGeminiClient(response_text="A mutex provides mutual exclusion [S1].")

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
    )

    req = AskRequest(question="What is a mutex?", document_ids=["doc_1"])

    # 1. conversation_history=None
    resp_none = service.generate_answer(req, conversation_history=None)
    prompt_none = fake_client.last_call_args["contents"]
    assert "=== CONVERSATION DIALOGUE CONTEXT ===" not in prompt_none
    assert resp_none.question == "What is a mutex?"

    # 2. conversation_history=[]
    resp_empty = service.generate_answer(req, conversation_history=[])
    prompt_empty = fake_client.last_call_args["contents"]
    assert "=== CONVERSATION DIALOGUE CONTEXT ===" not in prompt_empty
    assert resp_empty.question == "What is a mutex?"


def test_phase4_3_original_question_in_prompt_while_rewritten_query_used_for_retrieval():
    """Phase 4.3: Rewritten query used ONLY for retrieval; original question in prompt and response."""
    chunk = _create_mock_chunk(chunk_id="c1", text="LRU page replacement replaces least recently used page.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Standalone LRU page replacement algorithm",
        results_count=1,
        results=[chunk],
    )
    fake_client = FakeGeminiClient(response_text="LRU replaces least recently used pages [S1].")

    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "Standalone LRU page replacement algorithm"

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )

    history = [
        ConversationTurn(role="user", content="What is page replacement?"),
        ConversationTurn(role="assistant", content="Page replacement selects victim pages."),
    ]
    raw_question = "What is the LRU variant?"
    req = AskRequest(question=raw_question, document_ids=["doc_1"])

    resp = service.generate_answer(req, conversation_history=history)

    # 1. Retrieval called with rewritten query
    mock_retrieval.search.assert_called_once_with(
        query="Standalone LRU page replacement algorithm",
        top_k=req.top_k,
        document_id="doc_1",
    )

    # 2. Prompt contains raw question in USER QUESTION section
    prompt = fake_client.last_call_args["contents"]
    assert f"=== USER QUESTION ===\n{raw_question}\n=== END OF QUESTION ===" in prompt

    # 3. Rewritten retrieval query is NOT in USER QUESTION section
    user_q_section = prompt[prompt.find("=== USER QUESTION ==="):prompt.find("=== END OF QUESTION ===")]
    assert "Standalone LRU page replacement algorithm" not in user_q_section

    # 4. Response retains raw question
    assert resp.question == raw_question


@pytest.mark.parametrize("mode", ["strict_document", "document_plus_explanation", "general_tutor"])
def test_phase4_3_all_answer_modes_preserve_citations_and_structure(mode):
    """Phase 4.3: All three answer modes function with conversation history."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Scheduling algorithms.")
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Rewritten query",
        results_count=1,
        results=[chunk],
    )
    fake_client = FakeGeminiClient(response_text=f"Answer for {mode} [S1].")
    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "Rewritten query"

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )

    history = [
        ConversationTurn(role="user", content="Turn 1"),
        ConversationTurn(role="assistant", content="Turn 2"),
    ]
    req = AskRequest(question="Turn 3 question", document_ids=["doc_1"], answer_mode=mode)

    resp = service.generate_answer(req, conversation_history=history)

    assert resp.answer_mode == mode
    assert resp.question == "Turn 3 question"
    assert len(resp.citations) == 1
    assert resp.citations[0].source_id == "S1"

    prompt = fake_client.last_call_args["contents"]
    assert "=== CONVERSATION DIALOGUE CONTEXT ===" in prompt
    assert "Turn 1" in prompt
    assert "Turn 2" in prompt
    assert "Turn 3 question" in prompt


def test_phase4_3_insufficient_evidence_preserves_question_and_short_circuits():
    """Phase 4.3: Insufficient evidence short-circuits without Gemini call even with history."""
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Rewritten query",
        results_count=0,
        results=[],
    )
    fake_client = FakeGeminiClient(response_text="Should never be called")
    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "Rewritten query"

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )

    history = [ConversationTurn(role="user", content="Prior discussion")]
    req = AskRequest(question="Zero evidence question", document_ids=["doc_1"], answer_mode="strict_document")

    resp = service.generate_answer(req, conversation_history=history)

    assert resp.question == "Zero evidence question"
    assert resp.insufficient_evidence is True
    assert resp.retrieved_chunks_count == 0
    # Gemini generate_content was NOT called
    assert fake_client.models.generate_content.call_count == 0



