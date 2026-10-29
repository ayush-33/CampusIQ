"""API router for document management operations.

Provides endpoints for uploading academic PDFs, listing indexed documents,
and deleting documents. Delegates business logic and persistence to DocumentService.
"""

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.rag.embeddings import EmbeddingError, ModelLoadError
from app.rag.extractor import (
    EncryptedPDFError,
    ExtractionError,
    InvalidPDFError,
    NoTextExtractedError,
)
from app.rag.vectorstore import VectorStoreError
from app.schemas.chunk import ProcessingSummary
from app.schemas.document import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentUploadResponse,
)
from app.schemas.indexing import IndexingSummary
from app.services.document_indexing_service import (
    DocumentIndexingService,
    DocumentNotProcessedError,
    InvalidChunkDataError,
    get_document_indexing_service,
)
from app.services.document_processing_service import (
    DocumentProcessingService,
    get_document_processing_service,
)
from app.services.document_service import (
    DocumentError,
    DocumentNotFoundError,
    DocumentService,
    FileTooLargeError,
    InvalidFileError,
    MetadataCorruptedError,
    get_document_service,
)

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentUploadResponse,
    summary="Upload an academic PDF document",
    description="Validates and stores an uploaded PDF file, recording its metadata in the persistent manifest.",
)
async def upload_document(
    file: UploadFile = File(..., description="Academic PDF file to upload"),
    service: DocumentService = Depends(get_document_service),
) -> DocumentUploadResponse:
    """Handles PDF file upload, streaming validation, and metadata persistence."""
    try:
        metadata = await service.save_document(file)
        return DocumentUploadResponse(
            message="Document uploaded successfully",
            document=metadata,
        )
    except InvalidFileError as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(err),
        ) from err
    except FileTooLargeError as err:
        raise HTTPException(
            status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", status.HTTP_413_REQUEST_ENTITY_TOO_LARGE),
            detail=str(err),
        ) from err
    except MetadataCorruptedError as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document repository metadata is corrupted. Please contact the administrator.",
        ) from err
    except DocumentError as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while storing the document.",
        ) from err


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List uploaded documents",
    description="Retrieves a list of all currently stored document metadata records.",
)
def list_documents(
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """Returns the list of indexed academic documents and the total count."""
    try:
        documents = service.list_documents()
        return DocumentListResponse(
            documents=documents,
            total=len(documents),
        )
    except MetadataCorruptedError as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document repository metadata is corrupted. Please contact the administrator.",
        ) from err
    except DocumentError as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while retrieving document records.",
        ) from err


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete an uploaded document",
    description="Removes a document's stored PDF file and deletes its record from the metadata manifest.",
)
def delete_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentDeleteResponse:
    """Deletes the specified document by its unique identifier."""
    try:
        service.delete_document(document_id)
        return DocumentDeleteResponse(
            message="Document deleted successfully",
            document_id=document_id,
        )
    except DocumentNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(err),
        ) from err
    except MetadataCorruptedError as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document repository metadata is corrupted. Please contact the administrator.",
        ) from err
    except DocumentError as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while deleting the document.",
        ) from err


@router.post(
    "/{document_id}/process",
    status_code=status.HTTP_200_OK,
    response_model=ProcessingSummary,
    summary="Process an uploaded academic PDF document",
    description="Extracts text page-by-page from an uploaded PDF, recursively chunks it with page metadata, and atomically persists chunks.",
)
def process_document(
    document_id: str,
    service: DocumentProcessingService = Depends(get_document_processing_service),
) -> ProcessingSummary:
    """Extracts and chunks an uploaded academic PDF document by ID."""
    try:
        return service.process_document(document_id)
    except DocumentNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(err),
        ) from err
    except (InvalidPDFError, EncryptedPDFError) as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(err),
        ) from err
    except NoTextExtractedError as err:
        raise HTTPException(
            status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", status.HTTP_422_UNPROCESSABLE_ENTITY),
            detail=str(err),
        ) from err
    except (ExtractionError, DocumentError) as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing the document.",
        ) from err
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the document.",
        ) from err


@router.post(
    "/{document_id}/index",
    status_code=status.HTTP_200_OK,
    response_model=IndexingSummary,
    summary="Index a processed document into the vector store",
    description="Loads a document's extracted chunks, generates dense vector embeddings, and stores them in persistent ChromaDB.",
)
def index_document(
    document_id: str,
    service: DocumentIndexingService = Depends(get_document_indexing_service),
) -> IndexingSummary:
    """Embeds and indexes document chunks into persistent ChromaDB by ID."""
    try:
        return service.index_document(document_id)
    except DocumentNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(err),
        ) from err
    except DocumentNotProcessedError as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(err),
        ) from err
    except InvalidChunkDataError as err:
        raise HTTPException(
            status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", status.HTTP_422_UNPROCESSABLE_ENTITY),
            detail=str(err),
        ) from err
    except ModelLoadError as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embedding model service is currently unavailable.",
        ) from err
    except (EmbeddingError, VectorStoreError) as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while vector indexing the document.",
        ) from err
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while indexing the document.",
        ) from err

