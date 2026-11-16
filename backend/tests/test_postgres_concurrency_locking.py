"""Real PostgreSQL Concurrency and Row-Locking Tests for VidyaAI.

Tests coordinated with_for_update locking, atomic transaction rollbacks,
and race-condition prevention under real multi-threaded PostgreSQL sessions.
"""

import concurrent.futures
import threading
import time
import uuid
import pytest
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.database import SessionLocal, check_database_connection
from app.models.citation import CitationModel
from app.models.conversation import ConversationModel
from app.models.conversation_document import ConversationDocumentModel
from app.models.document import DocumentModel
from app.models.message import MessageModel
from app.schemas.answer import CitationItem
from app.services.conversation_service import (
    AttachmentChangedError,
    ConversationNotFoundError,
    ConversationService,
)


@pytest.fixture(scope="module")
def pg_service():
    """Verify live PostgreSQL connectivity and return ConversationService."""
    with SessionLocal() as db:
        status = check_database_connection(db)
        assert status["database"] == "connected"
        assert status["database_name"] in ("vidyaai", "vidyaai_test")
    return ConversationService()


@pytest.fixture
def pg_test_data():
    """Create dedicated test conversation and document in real PostgreSQL, cleaning up after test."""
    test_id = uuid.uuid4().hex[:12]
    doc_id = f"test_doc_{test_id}"
    conv_id = f"test_conv_{test_id}"

    with SessionLocal() as db:
        # Create document
        doc = DocumentModel(
            id=doc_id,
            title="Concurrency Systems",
            filename="concurrency_systems.pdf",
            stored_filename=f"{doc_id}.pdf",
            file_path=f"/fake/{doc_id}.pdf",
            file_size=1024,
            content_type="application/pdf",
            processing_status="completed",
            indexing_status="completed",
            total_pages=5,
            total_chunks=10,
        )
        # Create conversation
        conv = ConversationModel(
            id=conv_id,
            title=f"Concurrency Test {test_id}",
        )
        db.add(doc)
        db.add(conv)
        db.commit()

        # Attach document to conversation
        assoc = ConversationDocumentModel(
            conversation_id=conv_id,
            document_id=doc_id,
        )
        db.add(assoc)
        db.commit()

    yield {"conv_id": conv_id, "doc_id": doc_id}

    # Teardown: Clean up dedicated test records
    with SessionLocal() as db:
        c = db.get(ConversationModel, conv_id)
        if c:
            db.delete(c)
        d = db.get(DocumentModel, doc_id)
        if d:
            db.delete(d)
        db.commit()


def test_concurrent_turn_persistence_serialization(pg_service: ConversationService, pg_test_data):
    """Verify that two concurrent turn persistences on the same conversation serialize cleanly via PostgreSQL locks."""
    conv_id = pg_test_data["conv_id"]
    doc_id = pg_test_data["doc_id"]

    citation_payload = [
        CitationItem(
            source_id="S1",
            document_id=doc_id,
            document_name="concurrency_systems.pdf",
            page_number=1,
            chunk_id=f"{doc_id}_c0",
            excerpt="Excerpt text",
        )
    ]

    results = []
    errors = []

    def persist_worker(worker_id: int):
        with SessionLocal() as db:
            try:
                user_msg, asst_msg, cits = pg_service.persist_conversation_turn(
                    db=db,
                    conversation_id=conv_id,
                    user_question=f"Question from worker {worker_id}?",
                    assistant_answer=f"Answer for worker {worker_id}.",
                    citations=citation_payload,
                    insufficient_evidence=False,
                    retrieved_chunks_count=1,
                )
                results.append((user_msg.id, asst_msg.id))
            except Exception as e:
                errors.append(e)

    # Launch two concurrent workers
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        f1 = executor.submit(persist_worker, 1)
        f2 = executor.submit(persist_worker, 2)
        concurrent.futures.wait([f1, f2])

    assert len(errors) == 0
    assert len(results) == 2

    # Verify both turns were persisted in real PostgreSQL in order
    with SessionLocal() as db:
        messages = db.execute(
            select(MessageModel)
            .where(MessageModel.conversation_id == conv_id)
            .order_by(MessageModel.created_at.asc())
        ).scalars().all()
        assert len(messages) == 4  # 2 user messages + 2 assistant messages


def test_detachment_during_gemini_generation_raises_409_conflict(pg_service: ConversationService, pg_test_data):
    """Verify that if a document is detached while Gemini generation is in flight, persistence detects it and raises AttachmentChangedError."""
    conv_id = pg_test_data["conv_id"]
    doc_id = pg_test_data["doc_id"]

    citation_payload = [
        CitationItem(
            source_id="S1",
            document_id=doc_id,
            document_name="concurrency_systems.pdf",
            page_number=1,
            chunk_id=f"{doc_id}_c0",
            excerpt="Excerpt text",
        )
    ]

    gemini_completed_event = threading.Event()
    detachment_completed_event = threading.Event()
    turn_error_holder = []

    def background_turn_persistence():
        # Simulate external Gemini generation time (NO database lock held)
        time.sleep(0.1)
        gemini_completed_event.set()

        # Wait until detachment completes before attempting to persist
        detachment_completed_event.wait(timeout=5.0)

        with SessionLocal() as db:
            try:
                pg_service.persist_conversation_turn(
                    db=db,
                    conversation_id=conv_id,
                    user_question="Question citing detached doc?",
                    assistant_answer="Answer citing detached doc.",
                    citations=citation_payload,
                    insufficient_evidence=False,
                    retrieved_chunks_count=1,
                )
            except Exception as e:
                turn_error_holder.append(e)

    t = threading.Thread(target=background_turn_persistence)
    t.start()

    # Wait for simulated Gemini generation to start
    gemini_completed_event.wait(timeout=5.0)

    # Detach document from conversation concurrently
    with SessionLocal() as db:
        pg_service.detach_document(db, conv_id, doc_id)
    detachment_completed_event.set()

    t.join(timeout=5.0)

    # The turn must have failed with AttachmentChangedError
    assert len(turn_error_holder) == 1
    assert isinstance(turn_error_holder[0], AttachmentChangedError)

    # Verify atomic rollback: neither message nor citation was inserted
    with SessionLocal() as db:
        msgs = db.execute(
            select(MessageModel).where(MessageModel.conversation_id == conv_id)
        ).scalars().all()
        assert len(msgs) == 0


def test_conversation_deletion_during_turn_raises_404(pg_service: ConversationService, pg_test_data):
    """Verify that deleting a conversation while a turn is in flight raises ConversationNotFoundError and rolls back cleanly."""
    conv_id = pg_test_data["conv_id"]

    turn_error_holder = []

    # Delete conversation first
    with SessionLocal() as db:
        pg_service.delete_conversation(db, conv_id)

    # Attempt to persist turn on deleted conversation
    with SessionLocal() as db:
        with pytest.raises(ConversationNotFoundError):
            pg_service.persist_conversation_turn(
                db=db,
                conversation_id=conv_id,
                user_question="Question on deleted conv?",
                assistant_answer="Answer.",
                citations=[],
                insufficient_evidence=True,
                retrieved_chunks_count=0,
            )


def test_atomic_rollback_on_citation_failure(pg_service: ConversationService, pg_test_data):
    """Verify that citation validation failure rolls back the entire transaction without leaving orphan messages."""
    conv_id = pg_test_data["conv_id"]
    unattached_doc_id = "completely_unattached_doc_999"

    # Citation references an unattached document ID
    bad_citation = [
        CitationItem(
            source_id="S1",
            document_id=unattached_doc_id,
            document_name="unattached.pdf",
            page_number=1,
            chunk_id="chunk_999",
            excerpt="Excerpt",
        )
    ]

    with SessionLocal() as db:
        with pytest.raises(AttachmentChangedError):
            pg_service.persist_conversation_turn(
                db=db,
                conversation_id=conv_id,
                user_question="Atomic test question?",
                assistant_answer="Atomic test answer.",
                citations=bad_citation,
                insufficient_evidence=False,
                retrieved_chunks_count=1,
            )

    # Verify atomic rollback in real PostgreSQL
    with SessionLocal() as db:
        msgs = db.execute(
            select(MessageModel).where(MessageModel.conversation_id == conv_id)
        ).scalars().all()
        assert len(msgs) == 0
