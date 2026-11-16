"""API router for semantic retrieval and search operations.

Provides endpoint POST /api/search allowing students to submit natural-language
questions and receive ranked academic document passages with provenance citations.
Decoupled from LLM answer generation.
"""

from fastapi import APIRouter, Depends, HTTPException, status

from app.rag.embeddings import EmbeddingError, ModelLoadError
from app.rag.vectorstore import VectorStoreError
from app.schemas.retrieval import SearchRequest, SearchResponse
from app.services.document_service import DocumentNotFoundError
from app.services.retrieval_service import (
    QueryValidationError,
    RetrievalError,
    RetrievalService,
    RetrievedDataValidationError,
    get_retrieval_service,
)

router = APIRouter(prefix="/search", tags=["Search"])


@router.post(
    "",
    status_code=status.HTTP_200_OK,
    response_model=SearchResponse,
    summary="Semantic search across academic document chunks",
    description="Vectorizes a natural-language query and retrieves the top-K most relevant document passages with academic source citations.",
)
def search_documents(
    request: SearchRequest,
    service: RetrievalService = Depends(get_retrieval_service),
) -> SearchResponse:
    """Executes semantic search against indexed document chunks."""
    try:
        if request.document_ids and len(request.document_ids) > 1:
            return service.search(
                query=request.query,
                top_k=request.top_k,
                document_ids=request.document_ids,
            )
        return service.search(
            query=request.query,
            top_k=request.top_k,
            document_id=request.document_id,
        )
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
            detail="An unexpected error occurred during semantic search.",
        ) from err
