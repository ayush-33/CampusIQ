"""Unit tests for QueryRewriterService.

Verifies:
- Empty history causes zero Gemini calls.
- Valid follow-up produces a rewritten query.
- Self-contained question is preserved when Gemini returns it unchanged.
- Gemini timeout falls back safely to original question.
- Gemini API error falls back safely to original question.
- Empty response falls back safely to original question.
- Invalid response falls back safely to original question.
- Only the latest four history messages are formatted into prompt.
- Chronological ordering is preserved in the prompt.
- Configured output token, temperature, and timeout settings are strictly respected.
- Stripping outer quotes from rewritten response.
- Missing API key gracefully falls back to original question without raising.
"""

from unittest.mock import MagicMock
import httpx
import pytest
from google.genai import errors, types

from app.core.config import Settings
from app.rag.prompts import REWRITE_QUERY_SYSTEM_INSTRUCTION
from app.schemas.conversation import ConversationTurn
from app.services.query_rewriter_service import (
    QueryRewriterService,
    get_query_rewriter_service,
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
# Core Behavior Tests
# ---------------------------------------------------------------------------


def test_empty_history_causes_zero_gemini_calls():
    """When conversation history is None or empty, return question immediately with 0 Gemini calls."""
    fake_client = FakeGeminiClient(response_text="Should not be called")
    service = QueryRewriterService(gemini_client=fake_client)

    # 1. Test None history
    result_none = service.rewrite_query("What is paging?", None)
    assert result_none == "What is paging?"
    fake_client.models.generate_content.assert_not_called()

    # 2. Test empty list history
    result_empty = service.rewrite_query("What is segmentation?", [])
    assert result_empty == "What is segmentation?"
    fake_client.models.generate_content.assert_not_called()


def test_empty_question_returns_original_immediately():
    """Empty or whitespace-only question returns immediately without Gemini calls."""
    fake_client = FakeGeminiClient(response_text="Should not be called")
    service = QueryRewriterService(gemini_client=fake_client)

    assert service.rewrite_query("", [ConversationTurn(role="user", content="Hi")]) == ""
    assert service.rewrite_query("   ", [ConversationTurn(role="user", content="Hi")]) == "   "
    fake_client.models.generate_content.assert_not_called()


def test_valid_follow_up_produces_rewritten_query():
    """Follow-up referencing previous turn is rewritten into a standalone query."""
    fake_client = FakeGeminiClient(
        response_text="Can you give me an example of Dijkstra's algorithm?"
    )
    service = QueryRewriterService(gemini_client=fake_client)

    history = [
        ConversationTurn(role="user", content="Explain Dijkstra's algorithm."),
        ConversationTurn(
            role="assistant",
            content="Dijkstra's algorithm finds shortest paths in a weighted graph.",
        ),
    ]

    result = service.rewrite_query("Can you give me an example of that?", history)

    assert result == "Can you give me an example of Dijkstra's algorithm?"
    fake_client.models.generate_content.assert_called_once()


def test_self_contained_question_preserved_when_gemini_returns_unchanged():
    """Self-contained question is returned intact when Gemini outputs it unchanged."""
    fake_client = FakeGeminiClient(response_text="What is virtual memory?")
    service = QueryRewriterService(gemini_client=fake_client)

    history = [
        ConversationTurn(role="user", content="What is CPU scheduling?"),
        ConversationTurn(role="assistant", content="CPU scheduling manages process execution."),
    ]

    result = service.rewrite_query("What is virtual memory?", history)
    assert result == "What is virtual memory?"


def test_strips_enclosing_quotes_and_multiline_output():
    """Removes outer quotation marks and extra lines from model output."""
    # Enclosed in double quotes
    fake_client1 = FakeGeminiClient(response_text='"What is CPU scheduling?"')
    service1 = QueryRewriterService(gemini_client=fake_client1)
    history = [ConversationTurn(role="user", content="Hi")]
    assert service1.rewrite_query("Explain it", history) == "What is CPU scheduling?"

    # Enclosed in single quotes with extra lines
    fake_client2 = FakeGeminiClient(
        response_text="'What are the advantages of round-robin?'\n\nExtra commentary."
    )
    service2 = QueryRewriterService(gemini_client=fake_client2)
    assert (
        service2.rewrite_query("What are its advantages?", history)
        == "What are the advantages of round-robin?"
    )


# ---------------------------------------------------------------------------
# Fallback and Error Handling Tests
# ---------------------------------------------------------------------------


def test_gemini_timeout_falls_back_to_original_question():
    """Network/Gemini timeout returns the original question without raising."""
    fake_client = FakeGeminiClient(side_effect=httpx.TimeoutException("Request timed out"))
    service = QueryRewriterService(gemini_client=fake_client)

    history = [ConversationTurn(role="user", content="What is paging?")]
    result = service.rewrite_query("What are its benefits?", history)

    assert result == "What are its benefits?"


def test_gemini_api_error_falls_back_safely():
    """Gemini API error (e.g. rate limit, 500) returns original question without raising."""
    fake_client = FakeGeminiClient(
        side_effect=errors.APIError(
            code=429,
            response_json={"error": {"message": "Quota exhausted", "status": "RESOURCE_EXHAUSTED"}},
        )
    )
    service = QueryRewriterService(gemini_client=fake_client)

    history = [ConversationTurn(role="user", content="What is paging?")]
    result = service.rewrite_query("Explain that concept", history)

    assert result == "Explain that concept"


def test_empty_response_falls_back():
    """Empty or whitespace response falls back to the original question."""
    # Empty string
    fake_client1 = FakeGeminiClient(response_text="")
    service1 = QueryRewriterService(gemini_client=fake_client1)
    history = [ConversationTurn(role="user", content="What is paging?")]
    assert service1.rewrite_query("Explain it", history) == "Explain it"

    # Whitespace only
    fake_client2 = FakeGeminiClient(response_text="   \n\t  ")
    service2 = QueryRewriterService(gemini_client=fake_client2)
    assert service2.rewrite_query("Explain it", history) == "Explain it"


def test_invalid_none_response_text_falls_back():
    """None response.text falls back safely to original question."""
    fake_client = FakeGeminiClient(response_text=None)
    service = QueryRewriterService(gemini_client=fake_client)
    history = [ConversationTurn(role="user", content="What is paging?")]

    assert service.rewrite_query("Explain it", history) == "Explain it"


def test_missing_api_key_falls_back_safely():
    """When GEMINI_API_KEY is unset, service returns original question without raising."""
    settings = Settings()
    settings.GEMINI_API_KEY = ""
    service = QueryRewriterService(gemini_client=None, app_settings=settings)

    history = [ConversationTurn(role="user", content="Previous question")]
    result = service.rewrite_query("Follow-up question", history)
    assert result == "Follow-up question"


# ---------------------------------------------------------------------------
# History Bounding and Configuration Verification Tests
# ---------------------------------------------------------------------------


def test_only_latest_four_history_messages_are_passed():
    """When history exceeds 4 messages, only the most recent 4 are passed to the prompt."""
    fake_client = FakeGeminiClient(response_text="Rewritten standalone query")
    service = QueryRewriterService(gemini_client=fake_client)

    # 6 turns (3 complete exchanges)
    history = [
        ConversationTurn(role="user", content="Old Turn 1 User Question"),
        ConversationTurn(role="assistant", content="Old Turn 1 Assistant Answer"),
        ConversationTurn(role="user", content="Turn 2 User Question"),
        ConversationTurn(role="assistant", content="Turn 2 Assistant Answer"),
        ConversationTurn(role="user", content="Turn 3 User Question"),
        ConversationTurn(role="assistant", content="Turn 3 Assistant Answer"),
    ]

    service.rewrite_query("Follow-up on Turn 3", history)

    assert fake_client.last_call_args is not None
    prompt_contents = fake_client.last_call_args["contents"]

    # Turns 2 and 3 MUST be present
    assert "Turn 2 User Question" in prompt_contents
    assert "Turn 2 Assistant Answer" in prompt_contents
    assert "Turn 3 User Question" in prompt_contents
    assert "Turn 3 Assistant Answer" in prompt_contents

    # Old Turn 1 MUST NOT be present
    assert "Old Turn 1 User Question" not in prompt_contents
    assert "Old Turn 1 Assistant Answer" not in prompt_contents


def test_chronological_ordering_is_preserved_in_contents():
    """Messages formatted into prompt strictly preserve chronological order."""
    fake_client = FakeGeminiClient(response_text="Rewritten query")
    service = QueryRewriterService(gemini_client=fake_client)

    history = [
        ConversationTurn(role="user", content="T1 Question"),
        ConversationTurn(role="assistant", content="T1 Answer"),
        ConversationTurn(role="user", content="T2 Question"),
        ConversationTurn(role="assistant", content="T2 Answer"),
    ]

    service.rewrite_query("Current Q", history)

    prompt_contents = fake_client.last_call_args["contents"]
    idx_t1_q = prompt_contents.find("T1 Question")
    idx_t1_a = prompt_contents.find("T1 Answer")
    idx_t2_q = prompt_contents.find("T2 Question")
    idx_t2_a = prompt_contents.find("T2 Answer")
    idx_cur = prompt_contents.find("Current Q")

    assert idx_t1_q < idx_t1_a < idx_t2_q < idx_t2_a < idx_cur


def test_configured_output_token_and_timeout_settings_respected():
    """Configured max_output_tokens, temperature 0.0, and timeout options are passed to Gemini."""
    settings = Settings()
    settings.QUERY_REWRITER_TIMEOUT_SECONDS = 20.0
    settings.QUERY_REWRITER_MAX_OUTPUT_TOKENS = 120
    settings.GEMINI_MODEL_NAME = "gemini-test-model"

    fake_client = FakeGeminiClient(response_text="Rewritten query")
    service = QueryRewriterService(gemini_client=fake_client, app_settings=settings)

    history = [ConversationTurn(role="user", content="Q1")]
    service.rewrite_query("Follow up", history)

    call_args = fake_client.last_call_args
    assert call_args["model"] == "gemini-test-model"

    config: types.GenerateContentConfig = call_args["config"]
    assert config.temperature == 0.0
    assert config.max_output_tokens == 120
    assert config.system_instruction == REWRITE_QUERY_SYSTEM_INSTRUCTION
    assert config.http_options.timeout == 20000  # 20.0s * 1000ms
    assert config.http_options.retry_options.attempts == 1  # 0 retries


def test_query_rewriter_timeout_configuration_defaults_and_clamping(monkeypatch):
    """Verify QUERY_REWRITER_TIMEOUT_SECONDS default (15.0), custom values, clamping (10.0-30.0), and invalid fallbacks."""
    import os

    # 1. Default value when env var is unset
    monkeypatch.delenv("QUERY_REWRITER_TIMEOUT_SECONDS", raising=False)
    cfg_default = Settings()
    assert cfg_default.QUERY_REWRITER_TIMEOUT_SECONDS == 15.0

    # 2. Custom valid values work
    monkeypatch.setenv("QUERY_REWRITER_TIMEOUT_SECONDS", "22.5")
    cfg_valid = Settings()
    assert cfg_valid.QUERY_REWRITER_TIMEOUT_SECONDS == 22.5

    # 3. Values below 10 are clamped to 10.0
    monkeypatch.setenv("QUERY_REWRITER_TIMEOUT_SECONDS", "5.0")
    cfg_low = Settings()
    assert cfg_low.QUERY_REWRITER_TIMEOUT_SECONDS == 10.0

    monkeypatch.setenv("QUERY_REWRITER_TIMEOUT_SECONDS", "0.0")
    assert Settings().QUERY_REWRITER_TIMEOUT_SECONDS == 10.0

    monkeypatch.setenv("QUERY_REWRITER_TIMEOUT_SECONDS", "-10.0")
    assert Settings().QUERY_REWRITER_TIMEOUT_SECONDS == 10.0

    # 4. Values above 30 are clamped to 30.0
    monkeypatch.setenv("QUERY_REWRITER_TIMEOUT_SECONDS", "35.0")
    cfg_high = Settings()
    assert cfg_high.QUERY_REWRITER_TIMEOUT_SECONDS == 30.0

    monkeypatch.setenv("QUERY_REWRITER_TIMEOUT_SECONDS", "100.0")
    assert Settings().QUERY_REWRITER_TIMEOUT_SECONDS == 30.0

    # 5. Non-numeric values fall back to default 15.0
    monkeypatch.setenv("QUERY_REWRITER_TIMEOUT_SECONDS", "not-a-number")
    cfg_invalid = Settings()
    assert cfg_invalid.QUERY_REWRITER_TIMEOUT_SECONDS == 15.0

    monkeypatch.setenv("QUERY_REWRITER_TIMEOUT_SECONDS", "")
    assert Settings().QUERY_REWRITER_TIMEOUT_SECONDS == 15.0


def test_query_rewriter_service_uses_default_timeout_in_milliseconds():
    """Verify QueryRewriterService converts default 15.0s setting to 15000ms."""
    settings = Settings()
    assert settings.QUERY_REWRITER_TIMEOUT_SECONDS == 15.0

    fake_client = FakeGeminiClient(response_text="Query")
    service = QueryRewriterService(gemini_client=fake_client, app_settings=settings)
    history = [ConversationTurn(role="user", content="Q1")]
    service.rewrite_query("Q2", history)

    config = fake_client.last_call_args["config"]
    assert config.http_options.timeout == 15000


def test_dependency_provider_returns_singleton():
    """get_query_rewriter_service returns a singleton QueryRewriterService instance."""
    s1 = get_query_rewriter_service()
    s2 = get_query_rewriter_service()
    assert isinstance(s1, QueryRewriterService)
    assert s1 is s2
