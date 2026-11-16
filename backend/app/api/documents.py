"""API router for document management operations.

Provides endpoints for uploading academic PDFs, listing indexed documents,
and deleting documents. Delegates business logic and persistence to DocumentService
and synchronizes document lifecycle states with PostgreSQL DocumentModel.
"""

from typing import Optional
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.models.document import DocumentModel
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
    DocumentMetadata,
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


def _update_doc_status(
    db: Session,
    document_id: str,
    processing_status: Optional[str] = None,
    indexing_status: Optional[str] = None,
    total_pages: Optional[int] = None,
    total_chunks: Optional[int] = None,
) -> None:
    """Helper to update document status in PostgreSQL safely."""
    try:
        doc = db.get(DocumentModel, document_id)
        if doc is not None:
            if processing_status is not None:
                doc.processing_status = processing_status
            if indexing_status is not None:
                doc.indexing_status = indexing_status
            if total_pages is not None:
                doc.total_pages = total_pages
            if total_chunks is not None:
                doc.total_chunks = total_chunks
            db.commit()
    except IntegrityError as exc:
        db.rollback()
        logger.warning(
            "IntegrityError updating status for document %s: %s",
            document_id,
            exc,
        )
        raise
    except Exception:
        db.rollback()
        raise


@router.post(
    "/upload",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentUploadResponse,
    summary="Upload an academic PDF document",
    description="Validates and stores an uploaded PDF file, recording its metadata in the persistent manifest and PostgreSQL.",
)
async def upload_document(
    file: UploadFile = File(..., description="Academic PDF file to upload"),
    service: DocumentService = Depends(get_document_service),
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    """Handles PDF file upload, streaming validation, manifest recording, and PostgreSQL persistence."""
    try:
        metadata = await service.save_document(file)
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

    # Check if a completed document with identical content hash already exists
    if metadata.sha256_hash:
        stmt = (
            select(DocumentModel)
            .where(
                DocumentModel.sha256_hash == metadata.sha256_hash,
                DocumentModel.indexing_status == "completed",
            )
        )
        existing_completed = db.scalar(stmt)
        if existing_completed is not None:
            # File content is already successfully indexed.
            # Clean up the newly created duplicate file and manifest entry so no orphan remains
            try:
                service.delete_document(metadata.id)
            except Exception:
                pass

            return DocumentUploadResponse(
                message="Document content already indexed. Reusing existing document.",
                document=DocumentMetadata(
                    id=existing_completed.id,
                    filename=metadata.filename,
                    content_type=existing_completed.content_type,
                    size_bytes=existing_completed.file_size,
                    uploaded_at=existing_completed.created_at.isoformat(),
                    sha256_hash=existing_completed.sha256_hash,
                    indexing_status=existing_completed.indexing_status,
                ),
            )

    # Synchronize into PostgreSQL DocumentModel with compensating rollback on failure
    try:
        stored_filename = f"{metadata.id}.pdf"
        file_path = str((service.upload_dir / stored_filename).resolve())
        doc_model = DocumentModel(
            id=metadata.id,
            title=metadata.filename,
            filename=metadata.filename,
            stored_filename=stored_filename,
            file_path=file_path,
            file_size=metadata.size_bytes,
            content_type=metadata.content_type,
            sha256_hash=metadata.sha256_hash,
            processing_status="pending",
            indexing_status="pending",
            total_pages=0,
            total_chunks=0,
        )
        db.add(doc_model)
        db.commit()
    except Exception as db_exc:
        db.rollback()
        # Compensating cleanup: delete file and manifest entry so no orphan remains
        try:
            service.delete_document(metadata.id)
        except Exception:
            pass
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error: failed to record document metadata in database.",
        ) from db_exc

    return DocumentUploadResponse(
        message="Document uploaded successfully",
        document=metadata,
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List uploaded documents",
    description="Retrieves a list of all currently stored document metadata records.",
)
def list_documents(
    service: DocumentService = Depends(get_document_service),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    """Returns the list of indexed academic documents and the total count."""
    try:
        documents = service.list_documents()
        try:
            db_docs = {d.id: d for d in db.scalars(select(DocumentModel)).all()}
            enriched = []
            for doc in documents:
                db_doc = db_docs.get(doc.id)
                enriched.append(
                    DocumentMetadata(
                        id=doc.id,
                        filename=doc.filename,
                        content_type=doc.content_type,
                        size_bytes=doc.size_bytes,
                        uploaded_at=doc.uploaded_at,
                        sha256_hash=doc.sha256_hash or (db_doc.sha256_hash if db_doc else None),
                        indexing_status=db_doc.indexing_status if db_doc else "completed",
                    )
                )
            documents = enriched
        except Exception as enrich_err:
            logger.debug("Could not enrich documents with DB state: %s", enrich_err)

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
    description="Removes a document's stored PDF file, vectors, and cascades deletion in PostgreSQL.",
)
def delete_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
    db: Session = Depends(get_db),
) -> DocumentDeleteResponse:
    """Permanently deletes the specified document across filesystem, ChromaDB, and PostgreSQL."""
    # 1. Check existence in DB or manifest
    doc_in_db = db.get(DocumentModel, document_id)
    manifest = service._read_manifest()
    doc_in_manifest = document_id in manifest.get("documents", {})

    if not doc_in_db and not doc_in_manifest:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{document_id}' not found.",
        )

    # 2. Delete vectors, files, and manifest entry if in manifest
    if doc_in_manifest:
        try:
            service.delete_document(document_id)
        except DocumentNotFoundError:
            pass
        except MetadataCorruptedError as err:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Document repository metadata is corrupted. Please contact the administrator.",
            ) from err
        except DocumentError as err:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"An error occurred while deleting the document files: {err}",
            ) from err

    # 3. Delete DocumentModel from PostgreSQL (cascading conversation_documents & message_citations)
    if doc_in_db:
        try:
            db.delete(doc_in_db)
            db.commit()
        except Exception as db_exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to delete document from database: {db_exc}",
            ) from db_exc

    return DocumentDeleteResponse(
        message="Document deleted successfully",
        document_id=document_id,
    )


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
    db: Session = Depends(get_db),
) -> ProcessingSummary:
    """Extracts and chunks an uploaded academic PDF document by ID."""
    try:
        summary = service.process_document(document_id)
    except DocumentNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(err),
        ) from err
    except (InvalidPDFError, EncryptedPDFError) as err:
        _update_doc_status(db, document_id, processing_status="failed")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(err),
        ) from err
    except NoTextExtractedError as err:
        _update_doc_status(db, document_id, processing_status="failed")
        raise HTTPException(
            status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", status.HTTP_422_UNPROCESSABLE_ENTITY),
            detail=str(err),
        ) from err
    except (ExtractionError, DocumentError) as err:
        _update_doc_status(db, document_id, processing_status="failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing the document.",
        ) from err
    except Exception as err:
        _update_doc_status(db, document_id, processing_status="failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the document.",
        ) from err

    # Synchronize successful processing state into PostgreSQL
    _update_doc_status(
        db,
        document_id,
        processing_status="completed",
        total_pages=summary.total_pages,
        total_chunks=summary.total_chunks,
    )
    return summary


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
    db: Session = Depends(get_db),
) -> IndexingSummary:
    """Embeds and indexes document chunks into persistent ChromaDB by ID."""
    try:
        summary = service.index_document(document_id)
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
        _update_doc_status(db, document_id, indexing_status="failed")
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
        _update_doc_status(db, document_id, indexing_status="failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while vector indexing the document.",
        ) from err
    except Exception as err:
        _update_doc_status(db, document_id, indexing_status="failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while indexing the document.",
        ) from err

    # Synchronize successful indexing state into PostgreSQL
    _update_doc_status(db, document_id, indexing_status="completed")
    return summary
