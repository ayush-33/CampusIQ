"""Mocked unit tests for GeminiOCRService (no live API or network calls)."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from google.genai import errors, types
import pytest

from app.core.config import Settings
from app.services.gemini_ocr_service import (
    GeminiOCRAPIError,
    GeminiOCRConfigurationError,
    GeminiOCRDisabledError,
    GeminiOCRInputError,
    GeminiOCRRateLimitError,
    GeminiOCRResponseError,
    GeminiOCRService,
    GeminiOCRServiceUnavailableError,
    GeminiOCRTimeoutError,
    OCR_SYSTEM_INSTRUCTION,
    OCRTranscriptionResult,
)


def _make_ocr_settings(
    monkeypatch: pytest.MonkeyPatch,
    *,
    enabled: bool = True,
    api_key: str = "test-ocr-secret-key",
    model_name: str = "gemini-3.5-flash-lite",
    timeout_s: float = 45.0,
    total_timeout_s: float = 120.0,
    max_retries: int = 3,
    max_output_tokens: int = 4096,
) -> Settings:
    """Build isolated OCR Settings without reading ambient test overrides."""
    monkeypatch.setenv("GEMINI_OCR_ENABLED", "true" if enabled else "false")
    monkeypatch.setenv("GEMINI_API_KEY", api_key)
    monkeypatch.setenv("GEMINI_OCR_MODEL_NAME", model_name)
    monkeypatch.setenv("GEMINI_OCR_TIMEOUT_SECONDS", str(timeout_s))
    monkeypatch.setenv("GEMINI_OCR_TOTAL_TIMEOUT_SECONDS", str(total_timeout_s))
    monkeypatch.setenv("GEMINI_OCR_MAX_RETRIES", str(max_retries))
    monkeypatch.setenv("GEMINI_OCR_MAX_OUTPUT_TOKENS", str(max_output_tokens))
    return Settings()


def _make_mock_client(side_effect=None, text: str = "Extracted sample text") -> MagicMock:
    """Create a mocked Gemini client exposing models.generate_content."""
    mock_client = MagicMock()
    if side_effect is not None:
        mock_client.models.generate_content.side_effect = side_effect
    else:
        mock_client.models.generate_content.return_value = SimpleNamespace(text=text)
    return mock_client


def _make_api_error(
    code: int,
    status: str,
    message: str,
    headers: dict[str, str] | None = None,
) -> errors.APIError:
    """Construct a real google.genai.errors.APIError with optional HTTP headers."""
    response = None
    if headers is not None:
        req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models")
        response = httpx.Response(code, headers=headers, request=req)
    return errors.APIError(
        code,
        {"error": {"code": code, "status": status, "message": message}},
        response=response,
    )


def test_ocr_disabled_raises_before_client_or_api_key_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When GEMINI_OCR_ENABLED=false, transcription fails fast without invoking Gemini."""
    cfg = _make_ocr_settings(monkeypatch, enabled=False, api_key="")
    mock_client = _make_mock_client()
    service = GeminiOCRService(gemini_client=mock_client, app_settings=cfg)

    with pytest.raises(GeminiOCRDisabledError) as exc_info:
        service.transcribe_page_image(b"png-bytes", mime_type="image/png", page_number=1)

    assert exc_info.value.error_code == "ocr_disabled"
    mock_client.models.generate_content.assert_not_called()


def test_successful_printed_text_transcription_constructs_multimodal_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multimodal Part.from_bytes, config flags, and structured result on printed page."""
    cfg = _make_ocr_settings(
        monkeypatch,
        enabled=True,
        model_name="gemini-2.5-flash",
        max_output_tokens=2048,
    )
    mock_client = _make_mock_client(text="Chapter 1: Operating Systems\nProcesses and threads.")
    service = GeminiOCRService(gemini_client=mock_client, app_settings=cfg)

    image_payload = b"\x89PNG\r\n\x1a\nprinted-page-data"
    result = service.transcribe_page_image(
        image_bytes=image_payload,
        mime_type="image/png",
        page_number=2,
    )

    assert isinstance(result, OCRTranscriptionResult)
    assert result.extracted_text == "Chapter 1: Operating Systems\nProcesses and threads."
    assert result.model_name == "gemini-2.5-flash"
    assert result.extraction_method == "gemini_ocr"
    assert result.success is True
    assert result.status == "completed"
    assert result.processing_duration_seconds >= 0.0
    assert result.page_number == 2
    assert result.retry_count == 0
    assert result.error_code is None

    mock_client.models.generate_content.assert_called_once()
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-2.5-flash"
    contents = call_kwargs["contents"]
    assert isinstance(contents, list) and len(contents) == 2
    assert "page 2" in contents[0]
    assert isinstance(contents[1], types.Part)
    assert contents[1].inline_data is not None
    assert contents[1].inline_data.data == image_payload
    assert contents[1].inline_data.mime_type == "image/png"

    gen_config = call_kwargs["config"]
    assert isinstance(gen_config, types.GenerateContentConfig)
    assert gen_config.system_instruction == OCR_SYSTEM_INSTRUCTION
    assert gen_config.max_output_tokens == 2048
    assert gen_config.temperature == 0.0
    assert gen_config.http_options.retry_options.attempts == 1


def test_successful_handwritten_transcription_with_jpeg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify handwritten transcription using JPEG image bytes and no page number."""
    cfg = _make_ocr_settings(monkeypatch, enabled=True)
    handwritten_transcript = (
        "# Lecture 4 Handwritten Notes\n"
        "- Bellman-Ford recurrence: d(v) = min(d(v), d(u) + w(u, v))\n"
        "- Edge relaxation [illegible] after V-1 iterations."
    )
    mock_client = _make_mock_client(text=handwritten_transcript)
    service = GeminiOCRService(gemini_client=mock_client, app_settings=cfg)

    result = service.transcribe_page_image(
        image_bytes=b"\xff\xd8\xff\xe0handwritten-jpeg",
        mime_type="image/jpeg",
    )

    assert result.success is True
    assert result.page_number is None
    assert "[illegible]" in result.extracted_text
    assert result.extracted_text == handwritten_transcript


@pytest.mark.parametrize(
    ("image_bytes", "mime_type", "page_number"),
    [
        (b"", "image/png", 1),
        (b"not-empty", "application/pdf", 1),
        (b"not-empty", "text/plain", 1),
        (b"not-empty", "image/svg+xml", 1),
        (b"not-empty", "", 1),
        (b"not-empty", "image/png", 0),
        (b"not-empty", "image/png", -2),
        (None, "image/png", 1),
    ],
)
def test_image_mime_and_payload_validation(
    monkeypatch: pytest.MonkeyPatch,
    image_bytes,
    mime_type: str,
    page_number: int | None,
) -> None:
    """Reject empty bytes, unsupported MIME types, and invalid page numbers before calling Gemini."""
    cfg = _make_ocr_settings(monkeypatch, enabled=True)
    mock_client = _make_mock_client()
    service = GeminiOCRService(gemini_client=mock_client, app_settings=cfg)

    with pytest.raises(GeminiOCRInputError):
        service.transcribe_page_image(
            image_bytes=image_bytes,
            mime_type=mime_type,
            page_number=page_number,
        )

    mock_client.models.generate_content.assert_not_called()


def test_supported_webp_mime_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify image/webp (case-insensitive MIME normalization) is accepted cleanly."""
    cfg = _make_ocr_settings(monkeypatch, enabled=True)
    mock_client = _make_mock_client(text="WebP page text")
    service = GeminiOCRService(gemini_client=mock_client, app_settings=cfg)

    res = service.transcribe_page_image(b"RIFFwebpbytes", mime_type=" IMAGE/WEBP ")
    assert res.extracted_text == "WebP page text"


@pytest.mark.parametrize("empty_text", ["", "   \n\t  ", None])
def test_empty_gemini_response_raises_without_retry(
    monkeypatch: pytest.MonkeyPatch, empty_text
) -> None:
    """Empty or whitespace-only responses raise GeminiOCRResponseError without retrying."""
    cfg = _make_ocr_settings(monkeypatch, enabled=True, max_retries=3)
    mock_client = _make_mock_client(text=empty_text)
    service = GeminiOCRService(gemini_client=mock_client, app_settings=cfg)

    with pytest.raises(GeminiOCRResponseError):
        service.transcribe_page_image(b"img-bytes", mime_type="image/png", page_number=1)

    assert mock_client.models.generate_content.call_count == 1


def test_malformed_response_raises_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """None response, non-string text, or blocked .text accessor raises GeminiOCRResponseError."""
    cfg = _make_ocr_settings(monkeypatch, enabled=True, max_retries=3)

    # 1. None response
    client_none = _make_mock_client(side_effect=[None])
    with pytest.raises(GeminiOCRResponseError):
        GeminiOCRService(gemini_client=client_none, app_settings=cfg).transcribe_page_image(
            b"img", mime_type="image/png"
        )
    assert client_none.models.generate_content.call_count == 1

    # 2. Non-string text attribute
    client_dict = _make_mock_client(side_effect=[SimpleNamespace(text={"unexpected": True})])
    with pytest.raises(GeminiOCRResponseError):
        GeminiOCRService(gemini_client=client_dict, app_settings=cfg).transcribe_page_image(
            b"img", mime_type="image/png"
        )
    assert client_dict.models.generate_content.call_count == 1

    # 3. Property accessor raising ValueError (e.g., safety-blocked candidate)
    class BlockedResponse:
        @property
        def text(self):
            raise ValueError("Candidate blocked by safety filter")

    client_blocked = _make_mock_client(side_effect=[BlockedResponse()])
    with pytest.raises(GeminiOCRResponseError):
        GeminiOCRService(gemini_client=client_blocked, app_settings=cfg).transcribe_page_image(
            b"img", mime_type="image/png"
        )
    assert client_blocked.models.generate_content.call_count == 1


def test_authentication_errors_fail_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing API key or HTTP 401/403 authentication errors do not retry."""
    # 1. Missing API key
    cfg_no_key = _make_ocr_settings(monkeypatch, enabled=True, api_key="")
    with pytest.raises(GeminiOCRConfigurationError):
        GeminiOCRService(app_settings=cfg_no_key).transcribe_page_image(
            b"img", mime_type="image/png"
        )

    # 2. Upstream 401/403 APIError is never retried even when max_retries=3
    cfg = _make_ocr_settings(monkeypatch, enabled=True, max_retries=3)
    sleeps: list[float] = []
    auth_err = _make_api_error(401, "UNAUTHENTICATED", "API_KEY_INVALID")
    mock_client = _make_mock_client(side_effect=auth_err)
    service = GeminiOCRService(
        gemini_client=mock_client,
        app_settings=cfg,
        sleep_fn=sleeps.append,
    )

    with pytest.raises(GeminiOCRConfigurationError):
        service.transcribe_page_image(b"img", mime_type="image/png", page_number=1)

    assert mock_client.models.generate_content.call_count == 1
    assert sleeps == []


def test_permanent_client_error_400_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent 400 INVALID_ARGUMENT API errors are not retried."""
    cfg = _make_ocr_settings(monkeypatch, enabled=True, max_retries=3)
    bad_arg = _make_api_error(400, "INVALID_ARGUMENT", "Corrupted image bytes")
    mock_client = _make_mock_client(side_effect=bad_arg)
    sleeps: list[float] = []

    with pytest.raises(GeminiOCRAPIError):
        GeminiOCRService(
            gemini_client=mock_client,
            app_settings=cfg,
            sleep_fn=sleeps.append,
        ).transcribe_page_image(b"img", mime_type="image/png")

    assert mock_client.models.generate_content.call_count == 1
    assert sleeps == []


def test_rate_limit_retries_with_retry_after_and_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """429 rate-limit respects Retry-After header and recovers or raises GeminiOCRRateLimitError."""
    cfg = _make_ocr_settings(
        monkeypatch, enabled=True, max_retries=2, total_timeout_s=120.0
    )
    sleeps: list[float] = []
    err_429 = _make_api_error(
        429, "RESOURCE_EXHAUSTED", "Quota exceeded", headers={"Retry-After": "4"}
    )

    # Recover after single 429
    recover_client = _make_mock_client(
        side_effect=[err_429, SimpleNamespace(text="Recovered text")]
    )
    res = GeminiOCRService(
        gemini_client=recover_client,
        app_settings=cfg,
        sleep_fn=sleeps.append,
    ).transcribe_page_image(b"img", mime_type="image/png", page_number=3)

    assert res.extracted_text == "Recovered text"
    assert res.retry_count == 1
    assert len(sleeps) == 1 and sleeps[0] >= 4.0

    # Exhaust all retries on continuous 429
    sleeps_exhaust: list[float] = []
    exhaust_client = _make_mock_client(
        side_effect=[
            _make_api_error(429, "RESOURCE_EXHAUSTED", "Rate limit 1"),
            _make_api_error(429, "RESOURCE_EXHAUSTED", "Rate limit 2"),
            _make_api_error(429, "RESOURCE_EXHAUSTED", "Rate limit 3"),
        ]
    )
    with pytest.raises(GeminiOCRRateLimitError) as exc_info:
        GeminiOCRService(
            gemini_client=exhaust_client,
            app_settings=cfg,
            sleep_fn=sleeps_exhaust.append,
        ).transcribe_page_image(b"img", mime_type="image/png", page_number=3)

    assert exhaust_client.models.generate_content.call_count == 3
    assert len(sleeps_exhaust) == 2
    assert exc_info.value.retry_count == 2


def test_transient_error_retry_recovery_and_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient 503 errors retry up to max_retries; recover if succeeding or raise 503 error."""
    cfg = _make_ocr_settings(monkeypatch, enabled=True, max_retries=2)

    # 1. Recover on 3rd attempt (after 2 transient 503s)
    sleeps: list[float] = []
    client_ok = _make_mock_client(
        side_effect=[
            _make_api_error(503, "UNAVAILABLE", "Overloaded 1"),
            _make_api_error(503, "UNAVAILABLE", "Overloaded 2"),
            SimpleNamespace(text="Page text after transient recovery"),
        ]
    )
    result = GeminiOCRService(
        gemini_client=client_ok, app_settings=cfg, sleep_fn=sleeps.append
    ).transcribe_page_image(b"img", mime_type="image/png", page_number=1)

    assert result.extracted_text == "Page text after transient recovery"
    assert result.retry_count == 2
    assert client_ok.models.generate_content.call_count == 3
    assert len(sleeps) == 2

    # 2. Exhaust retries
    sleeps_fail: list[float] = []
    client_fail = _make_mock_client(
        side_effect=[
            _make_api_error(503, "UNAVAILABLE", "Down 1"),
            _make_api_error(503, "UNAVAILABLE", "Down 2"),
            _make_api_error(503, "UNAVAILABLE", "Down 3"),
        ]
    )
    with pytest.raises(GeminiOCRServiceUnavailableError) as exc_info:
        GeminiOCRService(
            gemini_client=client_fail, app_settings=cfg, sleep_fn=sleeps_fail.append
        ).transcribe_page_image(b"img", mime_type="image/png", page_number=1)

    assert client_fail.models.generate_content.call_count == 3
    assert exc_info.value.retry_count == 2


def test_timeout_handling_retries_and_raises_ocr_timeout_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify TimeoutError / httpx.TimeoutException retries boundedly then raises GeminiOCRTimeoutError."""
    cfg = _make_ocr_settings(
        monkeypatch, enabled=True, timeout_s=12.0, total_timeout_s=60.0, max_retries=1
    )
    sleeps: list[float] = []
    mock_client = _make_mock_client(
        side_effect=[TimeoutError("read timed out"), httpx.ReadTimeout("still timed out")]
    )
    service = GeminiOCRService(
        gemini_client=mock_client, app_settings=cfg, sleep_fn=sleeps.append
    )

    with pytest.raises(GeminiOCRTimeoutError) as exc_info:
        service.transcribe_page_image(b"img", mime_type="image/png", page_number=5)

    assert mock_client.models.generate_content.call_count == 2
    assert len(sleeps) == 1
    assert exc_info.value.retry_count == 1
    # Verify per-attempt HttpOptions timeout uses GEMINI_OCR_TIMEOUT_SECONDS (12s -> 12000ms)
    sent_cfg = mock_client.models.generate_content.call_args_list[0].kwargs["config"]
    assert 1 <= sent_cfg.http_options.timeout <= 12000


def test_total_timeout_budget_aborts_early_when_retry_delay_exceeds_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Retry-After or elapsed time exceeds remaining total budget, abort early without sleeping."""
    cfg = _make_ocr_settings(
        monkeypatch, enabled=True, timeout_s=10.0, total_timeout_s=10.0, max_retries=3
    )
    sleeps: list[float] = []
    err_429_long = _make_api_error(
        429, "RESOURCE_EXHAUSTED", "Wait 30s", headers={"Retry-After": "30"}
    )
    mock_client = _make_mock_client(side_effect=err_429_long)
    service = GeminiOCRService(
        gemini_client=mock_client, app_settings=cfg, sleep_fn=sleeps.append
    )

    with pytest.raises(GeminiOCRRateLimitError):
        service.transcribe_page_image(b"img", mime_type="image/png", page_number=1)

    assert mock_client.models.generate_content.call_count == 1
    assert sleeps == []


def test_no_api_key_or_document_text_leakage_in_logs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Ensure secret API keys and transcribed document contents never appear in logs."""
    secret_key = "AIzaSy-OCR-SUPER-SECRET-KEY-987654"
    sensitive_text = "CONFIDENTIAL_EXAM_SOLUTION_TOKEN_XYZ_42"
    cfg = _make_ocr_settings(monkeypatch, enabled=True, api_key=secret_key, max_retries=0)

    # 1. Success logging does not contain API key or page transcript text
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        ok_client = _make_mock_client(text=sensitive_text)
        GeminiOCRService(gemini_client=ok_client, app_settings=cfg).transcribe_page_image(
            b"img", mime_type="image/png", page_number=1
        )
    success_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_key not in success_logs
    assert sensitive_text not in success_logs

    # 2. Failure message containing API key gets redacted from logs
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        leaking_err = _make_api_error(
            403, "PERMISSION_DENIED", f"Rejected api_key={secret_key}"
        )
        err_client = _make_mock_client(side_effect=leaking_err)
        with pytest.raises(GeminiOCRConfigurationError):
            GeminiOCRService(
                gemini_client=err_client, app_settings=cfg
            ).transcribe_page_image(b"img", mime_type="image/png", page_number=1)
    error_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_key not in error_logs


def test_preservation_of_ocr_transcription_output_structure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify tables, code indentation, math notation, lists, and [illegible] remain intact."""
    cfg = _make_ocr_settings(monkeypatch, enabled=True)
    structured_transcript = (
        "## Eigenvalues and Complexity\n\n"
        "1. First item\n"
        "2. Second item: $A v = \\lambda v$\n\n"
        "| Algorithm | Time |\n"
        "| --- | --- |\n"
        "| BFS | O(V + E) |\n\n"
        "```python\n"
        "def fib(n):\n"
        "    return n if n < 2 else fib(n - 1) + fib(n - 2)\n"
        "```\n"
        "Margin note: [illegible]"
    )
    mock_client = _make_mock_client(text=f"\n  {structured_transcript}\n")
    service = GeminiOCRService(gemini_client=mock_client, app_settings=cfg)

    res = service.transcribe_page_image(b"img", mime_type="image/png", page_number=4)
    assert res.extracted_text == structured_transcript


def test_no_unexpected_calls_to_answer_generation_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify OCR transcription never instantiates or invokes AnswerGenerationService."""
    cfg = _make_ocr_settings(monkeypatch, enabled=True)
    mock_client = _make_mock_client(text="Independent OCR output")

    with (
        patch("app.services.answer_generation_service.AnswerGenerationService") as mock_ags,
        patch(
            "app.services.answer_generation_service.get_answer_generation_service"
        ) as mock_get_ags,
    ):
        res = GeminiOCRService(
            gemini_client=mock_client, app_settings=cfg
        ).transcribe_page_image(b"img", mime_type="image/png", page_number=1)

    assert res.extracted_text == "Independent OCR output"
    mock_ags.assert_not_called()
    mock_get_ags.assert_not_called()
