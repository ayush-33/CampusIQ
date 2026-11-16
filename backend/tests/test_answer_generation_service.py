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
