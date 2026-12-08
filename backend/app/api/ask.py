"""API router for grounded question answering with citations.

Provides endpoint POST /api/ask allowing students to submit questions against
indexed academic materials and receive answers grounded in retrieved passages
with validated academic citations. Supports standalone RAG and conversation-scoped
RAG with atomic message and citation persistence.
"""

import logging
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.rag.embeddings import EmbeddingError, ModelLoadError
from app.rag.vectorstore import VectorStoreError
from app.schemas.answer import AskRequest, AskResponse
from app.schemas.conversation import ConversationTurn
from app.services.answer_generation_service import (
    AnswerGenerationService,
    GeminiAPIError,
    GeminiConfigurationError,
    GeminiRateLimitError,
    GeminiResponseError,
    GeminiTimeoutError,
    get_answer_generation_service,
)
from app.services.conversational_service import (
    classify_conversational_message,
    get_conversational_response,
)
from app.services.conversation_service import (
    AttachmentChangedError,
    ConversationNotFoundError,
    ConversationService,
    InvalidConversationDataError,
    get_conversation_service,
)
from app.services.document_service import DocumentNotFoundError
from app.services.retrieval_service import (
    QueryValidationError,
    RetrievalError,
    RetrievedDataValidationError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ask", tags=["Ask"])


def _generate_answer_with_history(
    service: AnswerGenerationService,
    request: AskRequest,
    conversation_history: Optional[List[ConversationTurn]],
) -> AskResponse:
    """Invoke service.generate_answer with backward-compatibility for legacy single-argument mocks."""
    try:
        return service.generate_answer(
            request,
            conversation_history=conversation_history,
        )
    except TypeError as err:
        if "conversation_history" in str(err) or "unexpected keyword argument" in str(err):
            return service.generate_answer(request)
        raise


@router.post(
    "",
    status_code=status.HTTP_200_OK,
    response_model=AskResponse,
    summary="Ask a question against academic documents",
    description="Retrieves relevant academic passages, generates a grounded answer via Google Gemini, and returns validated source citations.",
)
def ask_question(
    request: AskRequest,
    db: Session = Depends(get_db),
    service: AnswerGenerationService = Depends(get_answer_generation_service),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> AskResponse:
    """Answers a student's natural-language question grounded in indexed documents."""
    # -----------------------------------------------------------------------
    # 1. Document Filter Conflict Check (Clarification 2)
    # -----------------------------------------------------------------------
    if request.conversation_id:
        if request.document_id or request.document_ids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Explicit document_id or document_ids filters cannot be combined with conversation_id. Documents are scoped automatically by the conversation.",
            )

    # -----------------------------------------------------------------------
    # 2. Conversational Fast Path (Stage 3.2C)
    # -----------------------------------------------------------------------
    # Detect pure greetings, conversational questions, acknowledgements, and farewells.
    # Completely avoids embeddings, ChromaDB queries, and Gemini LLM calls.
    conversational_intent = classify_conversational_message(request.question)
    if conversational_intent is not None:
        answer_text = get_conversational_response(conversational_intent)
        answer_mode = request.answer_mode or "document_plus_explanation"

        # Active conversation: validate existence and persist turn atomically
        if request.conversation_id:
            try:
                conversation_service.get_conversation(db, request.conversation_id)
            except ConversationNotFoundError as err:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=str(err),
                ) from err
            except SQLAlchemyError:
                logger.exception("Database error retrieving conversation %s", request.conversation_id)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="A database error occurred while retrieving the conversation.",
                )

            try:
                user_msg, asst_msg, _ = conversation_service.persist_conversation_turn(
                    db=db,
                    conversation_id=request.conversation_id,
                    user_question=request.question,
                    assistant_answer=answer_text,
                    citations=[],
                    insufficient_evidence=False,
                    retrieved_chunks_count=0,
                )
                return AskResponse(
                    question=request.question,
                    answer=answer_text,
                    citations=[],
                    retrieved_chunks_count=0,
                    insufficient_evidence=False,
                    conversation_id=request.conversation_id,
                    user_message_id=user_msg.id,
                    assistant_message_id=asst_msg.id,
                    answer_mode=answer_mode,
                )
            except AttachmentChangedError as err:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Attached documents changed while generating the response. Please resubmit your question.",
                ) from err
            except ConversationNotFoundError as err:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=str(err),
                ) from err
            except InvalidConversationDataError as err:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=str(err),
                ) from err
            except SQLAlchemyError:
                logger.exception("Database error while persisting conversational turn for %s", request.conversation_id)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="A database error occurred while saving the conversation turn.",
                )

        # Standalone conversational request (no conversation_id)
        return AskResponse(
            question=request.question,
            answer=answer_text,
            citations=[],
            retrieved_chunks_count=0,
            insufficient_evidence=False,
            conversation_id=None,
            user_message_id=None,
            assistant_message_id=None,
            answer_mode=answer_mode,
        )

    # -----------------------------------------------------------------------
    # 3. Standalone RAG Mode (Backward Compatibility: conversation_id is None)
    # -----------------------------------------------------------------------
    if not request.conversation_id:
        try:
            return service.generate_answer(request)
        except DocumentNotFoundError as err:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(err),
            ) from err
        except QueryValidationError as err:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(err),
            ) from err
        except GeminiConfigurationError as err:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Gemini answer generation service is not properly configured.",
            ) from err
        except GeminiTimeoutError as err:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Answer generation timed out. Please try again.",
            ) from err
        except GeminiRateLimitError as err:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Gemini API rate limit or quota exceeded. Please try again later.",
            ) from err
        except GeminiResponseError as err:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Upstream answer generation service returned an invalid or empty response.",
            ) from err
        except GeminiAPIError as err:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Upstream answer generation service encountered an error.",
            ) from err
        except ModelLoadError as err:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Embedding model service is currently unavailable.",
            ) from err
        except RetrievedDataValidationError as err:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Retrieved document chunk contains invalid or corrupted metadata.",
            ) from err
        except (EmbeddingError, VectorStoreError, RetrievalError) as err:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An error occurred while retrieving relevant document passages.",
            ) from err
        except Exception as err:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An unexpected error occurred during answer generation.",
            ) from err

    # -----------------------------------------------------------------------
    # 3. Conversation-Aware RAG Mode
    # -----------------------------------------------------------------------
    # Step A: Validate conversation existence and retrieve attached documents snapshot
    try:
        conversation = conversation_service.get_conversation(db, request.conversation_id)
    except ConversationNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(err),
        ) from err
    except SQLAlchemyError:
        logger.exception("Database error retrieving conversation %s", request.conversation_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while retrieving the conversation.",
        )

    attached_doc_ids = [doc.id for doc in conversation.documents]
    answer_mode = request.answer_mode or "document_plus_explanation"

    # Step B: Retrieve Recent Conversation History (Phase 4.1)
    # Retrieves the latest N turns in chronological order prior to the current question
    try:
        conversation_history = conversation_service.get_recent_conversation_history(
            db=db,
            conversation_id=request.conversation_id,
        )
    except ConversationNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(err),
        ) from err
    except SQLAlchemyError:
        logger.exception("Database error retrieving history for conversation %s", request.conversation_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while retrieving conversation history.",
        )

    # Step C: Zero Attached Documents Handling
    # In general_tutor mode, answering works without attached documents using general knowledge.
    # In document-grounded modes, short-circuit and persist explanatory turn without search.
    if not attached_doc_ids:
        if answer_mode == "general_tutor":
            tutor_request = AskRequest(
                question=request.question,
                top_k=request.top_k,
                answer_mode="general_tutor",
            )
            try:
                rag_response = _generate_answer_with_history(
                    service=service,
                    request=tutor_request,
                    conversation_history=conversation_history,
                )
            except GeminiConfigurationError as err:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Gemini answer generation service is not properly configured.",
                ) from err
            except GeminiTimeoutError as err:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="Answer generation timed out. Please try again.",
                ) from err
            except GeminiRateLimitError as err:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Gemini API rate limit or quota exceeded. Please try again later.",
                ) from err
            except GeminiResponseError as err:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Upstream answer generation service returned an invalid or empty response.",
                ) from err
            except GeminiAPIError as err:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Upstream answer generation service encountered an error.",
                ) from err
            except Exception as err:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="An unexpected error occurred during answer generation.",
                ) from err

            try:
                user_msg, asst_msg, _ = conversation_service.persist_conversation_turn(
                    db=db,
                    conversation_id=request.conversation_id,
                    user_question=request.question,
                    assistant_answer=rag_response.answer,
                    citations=[],
                    insufficient_evidence=False,
                    retrieved_chunks_count=0,
                )
                return AskResponse(
                    question=request.question,
                    answer=rag_response.answer,
                    citations=[],
                    retrieved_chunks_count=0,
                    insufficient_evidence=False,
                    conversation_id=request.conversation_id,
                    user_message_id=user_msg.id,
                    assistant_message_id=asst_msg.id,
                    answer_mode=answer_mode,
                )
            except SQLAlchemyError:
                logger.exception("Database error saving general tutor turn for %s", request.conversation_id)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="A database error occurred while saving the conversation turn.",
                )

        no_docs_answer = (
            "No academic documents are attached to this conversation. "
            "Please attach documents before asking questions."
        )
        try:
            user_msg, asst_msg, _ = conversation_service.persist_conversation_turn(
                db=db,
                conversation_id=request.conversation_id,
                user_question=request.question,
                assistant_answer=no_docs_answer,
                citations=[],
                insufficient_evidence=True,
                retrieved_chunks_count=0,
            )
            return AskResponse(
                question=request.question,
                answer=no_docs_answer,
                citations=[],
                retrieved_chunks_count=0,
                insufficient_evidence=True,
                conversation_id=request.conversation_id,
                user_message_id=user_msg.id,
                assistant_message_id=asst_msg.id,
                answer_mode=answer_mode,
            )
        except SQLAlchemyError:
            logger.exception("Database error saving zero-attachment turn for %s", request.conversation_id)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="A database error occurred while saving the conversation turn.",
            )

    # Step D: Scoped Retrieval & Grounded Generation via Gemini
    # Build scoped request passing only attached document IDs and answer_mode
    scoped_request = AskRequest(
        question=request.question,
        top_k=request.top_k,
        document_ids=attached_doc_ids,
        answer_mode=answer_mode,
    )

    try:
        rag_response = _generate_answer_with_history(
            service=service,
            request=scoped_request,
            conversation_history=conversation_history,
        )
    except DocumentNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(err),
        ) from err
    except QueryValidationError as err:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(err),
        ) from err
    except GeminiConfigurationError as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gemini answer generation service is not properly configured.",
        ) from err
    except GeminiTimeoutError as err:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Answer generation timed out. Please try again.",
        ) from err
    except GeminiRateLimitError as err:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Gemini API rate limit or quota exceeded. Please try again later.",
        ) from err
    except GeminiResponseError as err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Upstream answer generation service returned an invalid or empty response.",
        ) from err
    except GeminiAPIError as err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Upstream answer generation service encountered an error.",
        ) from err
    except ModelLoadError as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embedding model service is currently unavailable.",
        ) from err
    except RetrievedDataValidationError as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Retrieved document chunk contains invalid or corrupted metadata.",
        ) from err
    except (EmbeddingError, VectorStoreError, RetrievalError) as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while retrieving relevant document passages.",
        ) from err
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during answer generation.",
        ) from err

    # Step D: Atomic Database Persistence with Coordinated Locking (Clarifications 3 & 4)
    try:
        user_msg, asst_msg, _ = conversation_service.persist_conversation_turn(
            db=db,
            conversation_id=request.conversation_id,
            user_question=request.question,
            assistant_answer=rag_response.answer,
            citations=rag_response.citations,
            insufficient_evidence=rag_response.insufficient_evidence,
            retrieved_chunks_count=rag_response.retrieved_chunks_count,
        )
    except AttachmentChangedError as err:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Attached documents changed while generating the response. Please resubmit your question.",
        ) from err
    except ConversationNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(err),
        ) from err
    except InvalidConversationDataError as err:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(err),
        ) from err
    except SQLAlchemyError:
        logger.exception("Database error while persisting conversation turn for %s", request.conversation_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while saving the conversation turn.",
        )

    # Step E: Construct and return response with persisted message IDs
    return AskResponse(
        question=rag_response.question,
        answer=rag_response.answer,
        citations=rag_response.citations,
        retrieved_chunks_count=rag_response.retrieved_chunks_count,
        insufficient_evidence=rag_response.insufficient_evidence,
        conversation_id=request.conversation_id,
        user_message_id=user_msg.id,
        assistant_message_id=asst_msg.id,
        answer_mode=answer_mode,
    )
