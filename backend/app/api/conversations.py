"""API router for conversation management and study session history.

Provides REST endpoints for:
- Creating, listing, retrieving, renaming, and deleting conversations.
- Attaching and detaching reusable academic documents.
- Listing documents attached to a conversation.
- Retrieving chronological message history with citations.

Delegates persistence and business logic to ConversationService.
"""

import logging
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.schemas.conversation import (
    AttachDocumentRequest,
    AttachedDocumentResponse,
    ConversationCreate,
    ConversationDetail,
    ConversationListResponse,
    ConversationUpdate,
    MessageListResponse,
    MessageResponse,
)
from app.services.conversation_service import (
    AssociationNotFoundError,
    ConversationNotFoundError,
    ConversationService,
    DocumentNotFoundError,
    DocumentNotIndexedError,
    InvalidConversationDataError,
    get_conversation_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/conversations", tags=["Conversations"])


# ---------------------------------------------------------------------------
# 1. Create a conversation
# ---------------------------------------------------------------------------
@router.post(
    "",
    response_model=ConversationDetail,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new study session",
)
def create_conversation(
    payload: Optional[ConversationCreate] = None,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDetail:
    """Create a new conversation with an optional custom title.

    If the title is omitted, it defaults to 'New Study Session'.
    """
    try:
        conv = service.create_conversation(db=db, data=payload)
        return ConversationDetail(
            id=conv.id,
            title=conv.title,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
            document_count=0,
            message_count=0,
            documents=[],
        )
    except InvalidConversationDataError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except SQLAlchemyError:
        logger.exception("Database error while creating conversation")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while creating the conversation.",
        )
    except Exception:
        logger.exception("Unexpected error while creating conversation")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while creating the conversation.",
        )


# ---------------------------------------------------------------------------
# 2. Get all conversations
# ---------------------------------------------------------------------------
@router.get(
    "",
    response_model=ConversationListResponse,
    status_code=status.HTTP_200_OK,
    summary="List conversations with summary counts",
)
def list_conversations(
    skip: int = Query(0, ge=0, description="Offset for pagination"),
    limit: int = Query(20, ge=1, le=100, description="Page size limit"),
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationListResponse:
    """Retrieve paginated conversations ordered by last updated timestamp."""
    try:
        summaries, total = service.get_conversations(db=db, skip=skip, limit=limit)
        return ConversationListResponse(
            conversations=summaries,
            total=total,
            skip=skip,
            limit=limit,
        )
    except SQLAlchemyError:
        logger.exception("Database error while listing conversations")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while retrieving conversations.",
        )
    except Exception:
        logger.exception("Unexpected error while listing conversations")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while retrieving conversations.",
        )


# ---------------------------------------------------------------------------
# 3. Get one conversation
# ---------------------------------------------------------------------------
@router.get(
    "/{conversation_id}",
    response_model=ConversationDetail,
    status_code=status.HTTP_200_OK,
    summary="Get conversation details and attached documents",
)
def get_conversation(
    conversation_id: str,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDetail:
    """Retrieve complete metadata and attached document list for a conversation."""
    try:
        return service.get_conversation(db=db, conversation_id=conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except SQLAlchemyError:
        logger.exception(
            "Database error while retrieving conversation %s", conversation_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while retrieving the conversation.",
        )
    except Exception:
        logger.exception(
            "Unexpected error while retrieving conversation %s", conversation_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while retrieving the conversation.",
        )


# ---------------------------------------------------------------------------
# 4. Update a conversation
# ---------------------------------------------------------------------------
@router.patch(
    "/{conversation_id}",
    response_model=ConversationDetail,
    status_code=status.HTTP_200_OK,
    summary="Rename a conversation",
)
def update_conversation(
    conversation_id: str,
    payload: ConversationUpdate,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDetail:
    """Update conversation title or other permitted metadata."""
    try:
        service.update_conversation(
            db=db, conversation_id=conversation_id, data=payload
        )
        return service.get_conversation(db=db, conversation_id=conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except InvalidConversationDataError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except SQLAlchemyError:
        logger.exception(
            "Database error while updating conversation %s", conversation_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while updating the conversation.",
        )
    except Exception:
        logger.exception(
            "Unexpected error while updating conversation %s", conversation_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while updating the conversation.",
        )


# ---------------------------------------------------------------------------
# 5. Delete a conversation
# ---------------------------------------------------------------------------
@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation",
)
def delete_conversation(
    conversation_id: str,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> None:
    """Permanently delete a conversation, cascading to messages and association records.

    Preserves source DocumentModel records in the library.
    """
    try:
        service.delete_conversation(db=db, conversation_id=conversation_id)
        return None
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except SQLAlchemyError:
        logger.exception(
            "Database error while deleting conversation %s", conversation_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while deleting the conversation.",
        )
    except Exception:
        logger.exception(
            "Unexpected error while deleting conversation %s", conversation_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while deleting the conversation.",
        )


# ---------------------------------------------------------------------------
# 6. Attach a document
# ---------------------------------------------------------------------------
@router.post(
    "/{conversation_id}/documents",
    response_model=AttachedDocumentResponse,
    status_code=status.HTTP_200_OK,
    summary="Attach an academic document to a conversation",
)
def attach_document(
    conversation_id: str,
    payload: AttachDocumentRequest,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> AttachedDocumentResponse:
    """Attach an existing academic document to a conversation.

    Idempotent: Repeated attachments safely return the existing association.
    """
    try:
        assoc = service.attach_document(
            db=db,
            conversation_id=conversation_id,
            document_id=payload.document_id,
        )
        return AttachedDocumentResponse.model_validate(assoc.document)
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except DocumentNotIndexedError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except InvalidConversationDataError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except SQLAlchemyError:
        logger.exception(
            "Database error attaching document %s to conversation %s",
            payload.document_id,
            conversation_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while attaching the document.",
        )
    except Exception:
        logger.exception(
            "Unexpected error attaching document %s to conversation %s",
            payload.document_id,
            conversation_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while attaching the document.",
        )


# ---------------------------------------------------------------------------
# 7. Get attached documents
# ---------------------------------------------------------------------------
@router.get(
    "/{conversation_id}/documents",
    response_model=List[AttachedDocumentResponse],
    status_code=status.HTTP_200_OK,
    summary="Get documents attached to a conversation",
)
def get_attached_documents(
    conversation_id: str,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> List[AttachedDocumentResponse]:
    """Retrieve all academic documents attached to the specified conversation."""
    try:
        conv = service.get_conversation(db=db, conversation_id=conversation_id)
        return conv.documents
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except SQLAlchemyError:
        logger.exception(
            "Database error fetching attached documents for %s", conversation_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while retrieving attached documents.",
        )
    except Exception:
        logger.exception(
            "Unexpected error fetching attached documents for %s", conversation_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while retrieving attached documents.",
        )


# ---------------------------------------------------------------------------
# 8. Detach a document
# ---------------------------------------------------------------------------
@router.delete(
    "/{conversation_id}/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Detach a document from a conversation",
)
def detach_document(
    conversation_id: str,
    document_id: str,
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> None:
    """Remove a document association from a conversation.

    Preserves the document record, PDF file, chunks, and ChromaDB vectors.
    """
    try:
        service.detach_document(
            db=db,
            conversation_id=conversation_id,
            document_id=document_id,
        )
        return None
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except AssociationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except SQLAlchemyError:
        logger.exception(
            "Database error detaching document %s from %s",
            document_id,
            conversation_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while detaching the document.",
        )
    except Exception:
        logger.exception(
            "Unexpected error detaching document %s from %s",
            document_id,
            conversation_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while detaching the document.",
        )


# ---------------------------------------------------------------------------
# 9. Get conversation messages
# ---------------------------------------------------------------------------
@router.get(
    "/{conversation_id}/messages",
    response_model=MessageListResponse,
    status_code=status.HTTP_200_OK,
    summary="Get chronological message history for a conversation",
)
def get_conversation_messages(
    conversation_id: str,
    skip: int = Query(0, ge=0, description="Offset for pagination"),
    limit: int = Query(50, ge=1, le=100, description="Page size limit"),
    db: Session = Depends(get_db),
    service: ConversationService = Depends(get_conversation_service),
) -> MessageListResponse:
    """Retrieve message history with citation provenance in chronological order."""
    try:
        messages, total = service.get_conversation_messages(
            db=db,
            conversation_id=conversation_id,
            skip=skip,
            limit=limit,
        )
        return MessageListResponse(
            messages=[MessageResponse.model_validate(msg) for msg in messages],
            total=total,
            skip=skip,
            limit=limit,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except SQLAlchemyError:
        logger.exception(
            "Database error fetching messages for conversation %s", conversation_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while retrieving messages.",
        )
    except Exception:
        logger.exception(
            "Unexpected error fetching messages for conversation %s", conversation_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while retrieving messages.",
        )

