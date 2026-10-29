"""API router for grounded question answering with citations.

Provides endpoint POST /api/ask allowing students to submit questions against
indexed academic materials and receive answers grounded in retrieved passages
with validated academic citations.
"""

from fastapi import APIRouter, Depends, HTTPException, status

from app.rag.embeddings import EmbeddingError, ModelLoadError
from app.rag.vectorstore import VectorStoreError
from app.schemas.answer import AskRequest, AskResponse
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
from app.services.retrieval_service import (
    QueryValidationError,
    RetrievalError,
    RetrievedDataValidationError,
)

router = APIRouter(prefix="/ask", tags=["Ask"])


@router.post(
    "",
    status_code=status.HTTP_200_OK,
    response_model=AskResponse,
    summary="Ask a question against academic documents",
    description="Retrieves relevant academic passages, generates a grounded answer via Google Gemini, and returns validated source citations.",
)
def ask_question(
    request: AskRequest,
    service: AnswerGenerationService = Depends(get_answer_generation_service),
) -> AskResponse:
    """Answers a student's natural-language question grounded in indexed documents."""
    try:
        return service.generate_answer(request)
    except DocumentNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(err),
        ) from err
    except QueryValidationError as err:
        raise HTTPException(
            status_code=getattr(
                status,
                "HTTP_422_UNPROCESSABLE_CONTENT",
                status.HTTP_422_UNPROCESSABLE_ENTITY,
            ),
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
