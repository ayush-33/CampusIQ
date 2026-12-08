"""Contextual Query Rewriter Service.

Transforms context-dependent conversational follow-up questions into standalone
retrieval queries before vector similarity search using Google Gemini.
"""

import logging
import time
from typing import Any, Optional, Sequence
import httpx
from google import genai
from google.genai import errors, types

from app.core.config import Settings, settings
from app.rag.prompts import (
    REWRITE_QUERY_SYSTEM_INSTRUCTION,
    build_query_rewriter_prompt,
)
from app.schemas.conversation import ConversationTurn

logger = logging.getLogger(__name__)


class QueryRewriterService:
    """Dedicated service for contextual query rewriting via Google Gemini."""

    def __init__(
        self,
        gemini_client: Optional[Any] = None,
        app_settings: Optional[Settings] = None,
    ) -> None:
        """Initialize service dependencies.

        Args:
            gemini_client: Optional pre-configured or mock Gemini client.
            app_settings: Application settings instance (or default global settings).
        """
        self._gemini_client = gemini_client
        self.settings = app_settings or settings

    def _get_or_create_client(self) -> Any:
        """Lazily initialize and return the Gemini client with configured options."""
        if self._gemini_client is not None:
            return self._gemini_client

        api_key = self.settings.GEMINI_API_KEY
        if not api_key:
            logger.warning("Gemini API key is not configured for query rewriter.")
            return None

        timeout_ms = int(self.settings.QUERY_REWRITER_TIMEOUT_SECONDS * 1000)
        http_options = types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        self._gemini_client = genai.Client(
            api_key=api_key,
            http_options=http_options,
        )
        return self._gemini_client

    def rewrite_query(
        self,
        question: str,
        conversation_history: Optional[Sequence[ConversationTurn]] = None,
    ) -> str:
        """Rewrite a context-dependent question into a standalone retrieval query using recent history.

        Args:
            question: The student's current question.
            conversation_history: Optional sequence of prior conversation turns in chronological order.

        Returns:
            Standalone query string suitable for dense vector retrieval. If rewriting
            fails, times out, or has no history, the original question is safely returned.
        """
        if not question or not isinstance(question, str) or not question.strip():
            return question or ""

        original_query = question.strip()

        # 1. Short-circuit if conversation history is empty (0 LLM calls, 0 latency overhead)
        if not conversation_history:
            return original_query

        # 2. Limit history to at most the most recent four history messages (2 full exchanges)
        bounded_history = conversation_history[-4:]

        # 3. Acquire Gemini client; fallback if unavailable
        client = self._get_or_create_client()
        if client is None:
            return original_query

        # 4. Build prompt bundle
        user_prompt = build_query_rewriter_prompt(
            question=original_query,
            history=bounded_history,
        )

        # 5. Configure content generation with strict bounds
        timeout_ms = int(self.settings.QUERY_REWRITER_TIMEOUT_SECONDS * 1000)
        config = types.GenerateContentConfig(
            system_instruction=REWRITE_QUERY_SYSTEM_INSTRUCTION,
            max_output_tokens=self.settings.QUERY_REWRITER_MAX_OUTPUT_TOKENS,
            temperature=0.0,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

        # 6. Execute generation with robust fallback handling
        start_time = time.monotonic()
        try:
            response = client.models.generate_content(
                model=self.settings.GEMINI_MODEL_NAME,
                contents=user_prompt,
                config=config,
            )
            elapsed_s = time.monotonic() - start_time
        except errors.APIError as e:
            elapsed_s = time.monotonic() - start_time
            logger.warning(
                "Gemini API error during query rewriting (elapsed=%.2fs): %s",
                elapsed_s,
                e,
            )
            return original_query
        except (TimeoutError, httpx.TimeoutException) as e:
            elapsed_s = time.monotonic() - start_time
            logger.warning(
                "Timeout contacting Gemini for query rewriting (elapsed=%.2fs): %s",
                elapsed_s,
                e,
            )
            return original_query
        except Exception as e:
            elapsed_s = time.monotonic() - start_time
            logger.warning(
                "Unexpected error during query rewriting (elapsed=%.2fs): %s",
                elapsed_s,
                e,
            )
            return original_query

        # 7. Extract, sanitize, and validate rewritten response text
        raw_text = getattr(response, "text", None)
        if not raw_text or not isinstance(raw_text, str) or not raw_text.strip():
            logger.warning("Query rewriter returned empty or non-string response.")
            return original_query

        lines = [line.strip() for line in raw_text.strip().splitlines() if line.strip()]
        if not lines:
            return original_query

        rewritten = lines[0]
        # Strip outer quotes if model enclosed query in quotes
        if (rewritten.startswith('"') and rewritten.endswith('"')) or (
            rewritten.startswith("'") and rewritten.endswith("'")
        ):
            rewritten = rewritten[1:-1].strip()

        if not rewritten:
            return original_query

        logger.info(
            "Query rewritten successfully in %.2fs (history_turns=%d, orig_chars=%d, rewritten_chars=%d)",
            elapsed_s,
            len(bounded_history),
            len(original_query),
            len(rewritten),
        )
        return rewritten


# Global default service instance for FastAPI dependency injection
default_query_rewriter_service: Optional[QueryRewriterService] = None


def get_query_rewriter_service() -> QueryRewriterService:
    """FastAPI dependency provider for QueryRewriterService."""
    global default_query_rewriter_service
    if default_query_rewriter_service is None:
        default_query_rewriter_service = QueryRewriterService()
    return default_query_rewriter_service
