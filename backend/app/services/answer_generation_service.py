"""Answer Generation Service.

Coordinates semantic retrieval of academic evidence chunks and Google Gemini
grounded answer generation, strictly validating source citations and ensuring
academic provenance.
"""

import logging
import time
from typing import Any, List, Optional
import httpx
from google import genai
from google.genai import errors, types

from app.core.config import Settings, settings
from app.rag.citations import clean_unsupported_citations, parse_citations
from app.rag.prompts import (
    INSUFFICIENT_EVIDENCE_PHRASE,
    build_grounded_prompt,
)
from app.schemas.answer import AskRequest, AskResponse
from app.schemas.conversation import ConversationTurn
from app.services.query_rewriter_service import (
    QueryRewriterService,
    get_query_rewriter_service,
)
from app.services.retrieval_service import (
    RetrievalService,
    get_retrieval_service,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Service Exceptions
# ---------------------------------------------------------------------------


class AnswerGenerationError(Exception):
    """Base exception for all answer generation service failures."""
    pass


class GeminiConfigurationError(AnswerGenerationError):
    """Raised when required Gemini configuration or API key is missing or invalid."""
    pass


class GeminiTimeoutError(AnswerGenerationError):
    """Raised when a request to the Gemini service times out."""
    pass


class GeminiRateLimitError(AnswerGenerationError):
    """Raised when Gemini API rate limit or quota is exhausted (HTTP 429)."""
    pass


class GeminiResponseError(AnswerGenerationError):
    """Raised when Gemini returns an empty, missing, or malformed response."""
    pass


class GeminiAPIError(AnswerGenerationError):
    """Raised when an unclassified Gemini API or network failure occurs."""
    pass


# ---------------------------------------------------------------------------
# Service Implementation
# ---------------------------------------------------------------------------


class AnswerGenerationService:
    """Orchestrates evidence retrieval and grounded answer generation via Gemini."""

    def __init__(
        self,
        retrieval_service: Optional[RetrievalService] = None,
        gemini_client: Optional[Any] = None,
        app_settings: Optional[Settings] = None,
        query_rewriter_service: Optional[QueryRewriterService] = None,
    ) -> None:
        """Initialize service dependencies.

        Args:
            retrieval_service: Semantic retrieval service instance (or default provider).
            gemini_client: Optional pre-configured or mock Gemini client.
            app_settings: Application settings instance (or default global settings).
            query_rewriter_service: Contextual query rewriter service instance (or default provider).
        """
        self.retrieval_service = retrieval_service or get_retrieval_service()
        self._gemini_client = gemini_client
        self.settings = app_settings or settings
        if query_rewriter_service is not None:
            self.query_rewriter_service = query_rewriter_service
        elif gemini_client is not None or app_settings is not None:
            self.query_rewriter_service = QueryRewriterService(
                gemini_client=gemini_client,
                app_settings=self.settings,
            )
        else:
            self.query_rewriter_service = get_query_rewriter_service()

    @staticmethod
    def get_retry_options() -> types.HttpRetryOptions:
        """Returns bounded HTTP retry options for transient upstream service errors.

        Configures at most 1 retry (attempts=2) for transient upstream errors:
        HTTP 503 (service unavailable) and HTTP 504 (upstream gateway timeout),
        with a 1.0s initial delay (max 2.0s), avoiding retries for non-transient
        client/auth errors (401, 403, 404, 429, 500).
        """
        return types.HttpRetryOptions(
            attempts=2,
            initial_delay=1.0,
            max_delay=2.0,
            http_status_codes=[503, 504],
        )

    def _get_or_create_client(self) -> Any:
        """Lazily initialize and return the Gemini client with configured options."""
        if self._gemini_client is not None:
            return self._gemini_client

        api_key = self.settings.GEMINI_API_KEY
        if not api_key:
            raise GeminiConfigurationError(
                "Gemini API key is not configured. Please set the GEMINI_API_KEY environment variable."
            )

        timeout_ms = int(self.settings.GEMINI_TIMEOUT_SECONDS * 1000)
        http_options = types.HttpOptions(
            timeout=timeout_ms,
            retry_options=self.get_retry_options(),
        )

        self._gemini_client = genai.Client(
            api_key=api_key,
            http_options=http_options,
        )
        return self._gemini_client

    def generate_answer(
        self,
        request: AskRequest,
        conversation_history: Optional[List[ConversationTurn]] = None,
    ) -> AskResponse:
        """Generate a grounded academic answer for a student's question.

        Workflow:
        1. Query the semantic retrieval service for relevant chunks.
        2. If 0 chunks retrieved, short-circuit and return an empty-evidence response
           without creating a Gemini client or contacting the Gemini API.
        3. Format retrieved evidence and instructions into a grounded prompt bundle.
        4. Check API key configuration and acquire Gemini client.
        5. Invoke Gemini with strict system instructions, max tokens, and timeout.
        6. Validate generated response text.
        7. Extract and validate source citations against trusted evidence mapping.
        8. Construct and return AskResponse with trusted citation provenance.

        Args:
            request: Validated AskRequest containing question, top_k, and optional document_id.
            conversation_history: Optional chronological list of prior conversation turns
                (ingested for Phase 4.2 query reformulation and Phase 4.3 conversational prompting).

        Returns:
            AskResponse containing answer text, validated citations, and evidence status.

        Raises:
            GeminiConfigurationError: If GEMINI_API_KEY is missing or invalid.
            GeminiTimeoutError: If Gemini API request times out.
            GeminiRateLimitError: If Gemini API quota or rate limits are exceeded.
            GeminiResponseError: If Gemini returns an empty or invalid response.
            GeminiAPIError: If generic Gemini communication or API errors occur.
            DocumentNotFoundError: If requested document_id does not exist in manifest.
            RetrievalError: If vector search or embedding generation fails.
        """
        answer_mode = request.answer_mode or "document_plus_explanation"
        history_turns = conversation_history or []
        if history_turns:
            logger.debug(
                "Ingested %d conversation turns for question answering context.",
                len(history_turns),
            )

        # 1. Retrieve relevant evidence chunks using the established retrieval service
        evidence_chunks = []
        retrieved_count = 0

        # In general_tutor mode without specified documents, skip retrieval and use general model knowledge
        has_doc_targets = bool(request.document_ids or request.document_id)
        if answer_mode != "general_tutor" or has_doc_targets:
            # Contextual Query Rewriting (Phase 4.2):
            # Transform context-dependent follow-up questions into standalone retrieval queries
            # using recent conversation history prior to vector similarity search.
            search_query = self.query_rewriter_service.rewrite_query(
                question=request.question,
                conversation_history=history_turns,
            )

            if request.document_ids and len(request.document_ids) > 1:
                search_response = self.retrieval_service.search(
                    query=search_query,
                    top_k=request.top_k,
                    document_ids=request.document_ids,
                )
            else:
                search_response = self.retrieval_service.search(
                    query=search_query,
                    top_k=request.top_k,
                    document_id=request.document_id,
                )

            evidence_chunks = search_response.results
            retrieved_count = len(evidence_chunks)

        # 2. Short-circuit if no relevant evidence exists for document-grounded modes
        if answer_mode != "general_tutor" and retrieved_count == 0:
            logger.info("No relevant chunks retrieved for query; returning no-evidence response.")
            return AskResponse(
                question=request.question,
                answer=INSUFFICIENT_EVIDENCE_PHRASE,
                citations=[],
                retrieved_chunks_count=0,
                insufficient_evidence=True,
                answer_mode=answer_mode,
            )

        # 3. Build grounded prompt bundle and evidence mapping for selected mode (Phase 4.3 conversational prompt)
        prompt_bundle = build_grounded_prompt(
            question=request.question,
            evidence_chunks=evidence_chunks,
            answer_mode=answer_mode,
            conversation_history=history_turns,
        )

        # 4. Check configuration and initialize Gemini client
        client = self._get_or_create_client()

        # 5. Execute Gemini content generation with bounded configuration
        # Strict mode uses 0.2 for maximum factual precision; explanation and tutor use slightly warmer settings
        temperature_map = {
            "strict_document": 0.2,
            "document_plus_explanation": 0.3,
            "general_tutor": 0.4,
        }
        temperature = temperature_map.get(answer_mode, 0.2)

        timeout_ms = int(self.settings.GEMINI_TIMEOUT_SECONDS * 1000)
        config = types.GenerateContentConfig(
            system_instruction=prompt_bundle.system_instruction,
            max_output_tokens=self.settings.GEMINI_MAX_OUTPUT_TOKENS,
            temperature=temperature,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                retry_options=self.get_retry_options(),
            ),
        )

        start_time = time.monotonic()
        try:
            response = client.models.generate_content(
                model=self.settings.GEMINI_MODEL_NAME,
                contents=prompt_bundle.user_prompt,
                config=config,
            )
            elapsed_s = time.monotonic() - start_time
            logger.info(
                "Gemini answer generation completed in %.2fs (model=%s, max_output_tokens=%d)",
                elapsed_s,
                self.settings.GEMINI_MODEL_NAME,
                self.settings.GEMINI_MAX_OUTPUT_TOKENS,
            )
        except errors.APIError as e:
            elapsed_s = time.monotonic() - start_time
            code = getattr(e, "code", None)
            status_str = str(getattr(e, "status", "")).upper()
            msg_str = str(getattr(e, "message", "")).upper()
            raw_status = getattr(e, "status", None)
            raw_msg = getattr(e, "message", None) or str(e)
            details = getattr(e, "details", None)

            # Safe diagnostic logging of upstream response metadata without sensitive data
            logger.info(
                "Upstream Gemini API error encountered: code=%s, status=%s, message=%s, details=%s, timeout_s=%.1f, elapsed_s=%.2f, model=%s, retries_enabled=%s",
                code,
                raw_status,
                raw_msg,
                details,
                self.settings.GEMINI_TIMEOUT_SECONDS,
                elapsed_s,
                self.settings.GEMINI_MODEL_NAME,
                True,
            )

            if code == 429 or "RESOURCE_EXHAUSTED" in status_str or "RESOURCE_EXHAUSTED" in msg_str:
                logger.warning(
                    "Gemini API rate limit or quota exceeded: code=%s, status=%s, elapsed_s=%.2f, model=%s, message=%s",
                    code,
                    raw_status,
                    elapsed_s,
                    self.settings.GEMINI_MODEL_NAME,
                    raw_msg,
                )
                raise GeminiRateLimitError(
                    "Gemini API rate limit or quota exceeded. Please try again later."
                ) from e

            if code in (408, 504) or "DEADLINE_EXCEEDED" in status_str or "DEADLINE_EXCEEDED" in msg_str:
                logger.warning(
                    "Gemini API request timed out: code=%s, status=%s, timeout_s=%.1f, elapsed_s=%.2f, model=%s, message=%s",
                    code,
                    raw_status,
                    self.settings.GEMINI_TIMEOUT_SECONDS,
                    elapsed_s,
                    self.settings.GEMINI_MODEL_NAME,
                    raw_msg,
                )
                raise GeminiTimeoutError("Request to Gemini service timed out.") from e

            if code in (401, 403) or "API_KEY_INVALID" in status_str or "API_KEY_INVALID" in msg_str:
                logger.error(
                    "Gemini API authentication failed: code=%s, status=%s, model=%s, message=%s",
                    code,
                    raw_status,
                    self.settings.GEMINI_MODEL_NAME,
                    raw_msg,
                )
                raise GeminiConfigurationError("Invalid Gemini API credentials.") from e

            if code == 503 or "UNAVAILABLE" in status_str or "UNAVAILABLE" in msg_str:
                logger.error(
                    "Gemini service unavailable: code=%s, status=%s, elapsed_s=%.2f, model=%s, message=%s",
                    code,
                    raw_status,
                    elapsed_s,
                    self.settings.GEMINI_MODEL_NAME,
                    raw_msg,
                )
                raise GeminiAPIError("Gemini service is temporarily unavailable. Please try again.") from e

            logger.error(
                "Gemini API error occurred: code=%s, status=%s, elapsed_s=%.2f, model=%s, message=%s, details=%s",
                code,
                raw_status,
                elapsed_s,
                self.settings.GEMINI_MODEL_NAME,
                raw_msg,
                details,
            )
            raise GeminiAPIError("Gemini API request failed.") from e

        except (TimeoutError, httpx.TimeoutException) as e:
            elapsed_s = time.monotonic() - start_time
            logger.warning(
                "Network timeout contacting Gemini service: %s after %.2fs (configured timeout=%.1fs, model=%s)",
                type(e).__name__,
                elapsed_s,
                self.settings.GEMINI_TIMEOUT_SECONDS,
                self.settings.GEMINI_MODEL_NAME,
            )
            raise GeminiTimeoutError("Request to Gemini service timed out.") from e

        except httpx.HTTPError as e:
            elapsed_s = time.monotonic() - start_time
            logger.error(
                "HTTP error contacting Gemini service: %s after %.2fs (model=%s, configured timeout=%.1fs)",
                type(e).__name__,
                elapsed_s,
                self.settings.GEMINI_MODEL_NAME,
                self.settings.GEMINI_TIMEOUT_SECONDS,
            )
            raise GeminiAPIError("Network communication with Gemini service failed.") from e

        except Exception as e:
            elapsed_s = time.monotonic() - start_time
            logger.error(
                "Unexpected error during Gemini answer generation: %s after %.2fs (model=%s)",
                type(e).__name__,
                elapsed_s,
                self.settings.GEMINI_MODEL_NAME,
            )
            raise GeminiAPIError("Failed to generate answer from Gemini.") from e

        # 6. Validate response text
        raw_text = getattr(response, "text", None)
        if not raw_text or not isinstance(raw_text, str) or not raw_text.strip():
            logger.warning("Gemini generated an empty or non-string response.")
            raise GeminiResponseError("Gemini returned an empty or invalid response.")

        clean_text = raw_text.strip()

        # 7. Extract citations and resolve metadata strictly from trusted evidence
        citations = parse_citations(clean_text, prompt_bundle.evidence_map)

        # Clean unsupported source markers (e.g. [S99]) while preserving valid ones and regular text
        valid_source_ids = set(prompt_bundle.evidence_map.keys())
        final_answer = clean_unsupported_citations(clean_text, valid_source_ids)

        # 8. Determine insufficient evidence flag based on answer mode
        lower_answer = final_answer.lower()
        insufficient_evidence = False

        if answer_mode == "strict_document":
            if (
                INSUFFICIENT_EVIDENCE_PHRASE.lower() in lower_answer
                or "insufficient academic evidence" in lower_answer
                or "insufficient evidence" in lower_answer
                or "insufficient information" in lower_answer
                or len(citations) == 0
            ):
                insufficient_evidence = True
        elif answer_mode == "document_plus_explanation":
            if (
                INSUFFICIENT_EVIDENCE_PHRASE.lower() in lower_answer
                or "insufficient academic evidence" in lower_answer
                or "insufficient direct evidence" in lower_answer
                or "do not contain direct evidence" in lower_answer
                or "insufficient evidence" in lower_answer
                or len(citations) == 0
            ):
                insufficient_evidence = True
        elif answer_mode == "general_tutor":
            # In general_tutor mode, absence of document citations is expected and normal
            insufficient_evidence = False

        return AskResponse(
            question=request.question,
            answer=final_answer,
            citations=citations,
            retrieved_chunks_count=retrieved_count,
            insufficient_evidence=insufficient_evidence,
            answer_mode=answer_mode,
        )


# Global default service instance for FastAPI dependency injection
default_answer_generation_service: Optional[AnswerGenerationService] = None


def get_answer_generation_service() -> AnswerGenerationService:
    """FastAPI dependency provider for AnswerGenerationService."""
    global default_answer_generation_service
    if default_answer_generation_service is None:
        default_answer_generation_service = AnswerGenerationService()
    return default_answer_generation_service
