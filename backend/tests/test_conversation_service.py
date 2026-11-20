"""Automated tests for ConversationService and Pydantic conversation schemas.

Validates conversation lifecycle, idempotent document attachments, chronological message
retrieval, citation provenance with strict isolation, and foreign-key cascade safety
using an isolated in-memory SQLite database with PRAGMA foreign_keys=ON.
"""

import time
import uuid
from datetime import datetime, timezone
import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from app.db.database import Base
from app.models.citation import CitationModel
from app.models.conversation import ConversationModel
from app.models.conversation_document import ConversationDocumentModel
from app.models.document import DocumentModel
from app.models.message import MessageModel
from app.schemas.conversation import (
    ConversationCreate,
    ConversationDetail,
    ConversationSummary,
    ConversationTurn,
    ConversationUpdate,
    MessageResponse,
)
from app.services.conversation_service import (
    AssociationNotFoundError,
    ConversationNotFoundError,
    ConversationService,
    DocumentNotFoundError,
    DocumentNotIndexedError,
    InvalidConversationDataError,
)


@pytest.fixture
def db_session():
    """Isolated in-memory SQLite database session with enforced foreign keys."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)

    with Session(engine) as session:
        yield session

    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def service():
    """ConversationService instance."""
    return ConversationService()


@pytest.fixture
def sample_document(db_session: Session) -> DocumentModel:
    """Helper fixture creating a reusable DocumentModel in the database."""
    doc_id = uuid.uuid4().hex
    doc = DocumentModel(
        id=doc_id,
        title="Introduction to Machine Learning",
        filename="intro_ml.pdf",
        stored_filename=f"{doc_id}.pdf",
        file_path=f"uploads/{doc_id}.pdf",
        file_size=102400,
        content_type="application/pdf",
        processing_status="completed",
        indexing_status="completed",
        total_pages=12,
        total_chunks=36,
    )
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)
    return doc


def test_sqlite_pragma_foreign_keys_enabled(db_session: Session):
    """Verify that PRAGMA foreign_keys=ON is active in the test engine."""
    fk_status = db_session.execute(text("PRAGMA foreign_keys")).scalar()
    assert fk_status == 1


# ---------------------------------------------------------------------------
# Conversation CRUD Tests
# ---------------------------------------------------------------------------


def test_create_conversation_custom_title(service: ConversationService, db_session: Session):
    """Test creating a conversation with an explicit title."""
    data = ConversationCreate(title="Deep Learning Study Group")
    conv = service.create_conversation(db_session, data)

    assert conv.id is not None
    assert len(conv.id) == 32
    assert conv.title == "Deep Learning Study Group"
    assert conv.created_at is not None
    assert conv.updated_at is not None


def test_create_conversation_default_title(service: ConversationService, db_session: Session):
    """Test creating a conversation without a title applies default 'New Study Session'."""
    conv = service.create_conversation(db_session, None)
    assert conv.title == "New Study Session"

    conv2 = service.create_conversation(db_session, ConversationCreate(title=None))
    assert conv2.title == "New Study Session"


def test_create_conversation_rejects_empty_and_whitespace_title():
    """Test schema validation rejects empty or whitespace-only titles on creation."""
    with pytest.raises(ValidationError):
        ConversationCreate(title="")

    with pytest.raises(ValidationError):
        ConversationCreate(title="   ")


def test_get_conversations_empty_state(service: ConversationService, db_session: Session):
    """Test listing conversations when none exist."""
    conversations, total = service.get_conversations(db_session, skip=0, limit=10)
    assert conversations == []
    assert total == 0


def test_get_conversations_pagination_and_aggregate_counts(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Test listing conversations with accurate message/document aggregate counts and pagination."""
    # Create 3 conversations
    c1 = service.create_conversation(db_session, ConversationCreate(title="Session 1"))
    c2 = service.create_conversation(db_session, ConversationCreate(title="Session 2"))
    c3 = service.create_conversation(db_session, ConversationCreate(title="Session 3"))

    # Attach document to c1
    service.attach_document(db_session, c1.id, sample_document.id)

    # Add 2 messages to c1
    service.create_message(db_session, c1.id, role="user", content="Hello")
    service.create_message(db_session, c1.id, role="assistant", content="Hi there")

    # Add 1 message to c2
    service.create_message(db_session, c2.id, role="user", content="Question")

    # List conversations with limit=2
    summaries, total = service.get_conversations(db_session, skip=0, limit=2)
    assert total == 3
    assert len(summaries) == 2

    # Check c1 summary metadata
    c1_summary = next(s for s in summaries if s.id == c1.id)
    assert c1_summary.title == "Session 1"
    assert c1_summary.document_count == 1
    assert c1_summary.message_count == 2

    # Check second page
    summaries_page2, total2 = service.get_conversations(db_session, skip=2, limit=2)
    assert total2 == 3
    assert len(summaries_page2) == 1


def test_get_conversation_success_with_document_metadata(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Test retrieving conversation details includes attached document metadata."""
    conv = service.create_conversation(db_session, ConversationCreate(title="Algorithms Session"))
    service.attach_document(db_session, conv.id, sample_document.id)
    service.create_message(db_session, conv.id, role="user", content="What is Dijkstra?")

    detail = service.get_conversation(db_session, conv.id)
    assert isinstance(detail, ConversationDetail)
    assert detail.id == conv.id
    assert detail.title == "Algorithms Session"
    assert detail.document_count == 1
    assert detail.message_count == 1
    assert len(detail.documents) == 1
    assert detail.documents[0].id == sample_document.id
    assert detail.documents[0].filename == sample_document.filename


def test_get_conversation_not_found_raises_conversation_not_found_error(
    service: ConversationService,
    db_session: Session,
):
    """Test retrieving a nonexistent conversation raises ConversationNotFoundError."""
    with pytest.raises(ConversationNotFoundError):
        service.get_conversation(db_session, "nonexistent_id_12345")


def test_update_conversation_rename_title(service: ConversationService, db_session: Session):
    """Test renaming a conversation updates title and timestamp."""
    conv = service.create_conversation(db_session, ConversationCreate(title="Old Name"))
    original_updated_at = conv.updated_at

    update_payload = ConversationUpdate(title="New Renamed Title")
    updated = service.update_conversation(db_session, conv.id, update_payload)

    assert updated.title == "New Renamed Title"
    assert updated.updated_at >= original_updated_at


def test_update_conversation_omitted_title_leaves_existing_title_unchanged(
    service: ConversationService,
    db_session: Session,
):
    """Test updating with omitted title leaves the original title intact."""
    conv = service.create_conversation(db_session, ConversationCreate(title="Preserved Title"))
    update_payload = ConversationUpdate()  # title is omitted

    updated = service.update_conversation(db_session, conv.id, update_payload)
    assert updated.title == "Preserved Title"


def test_update_conversation_rejects_null_title():
    """Test schema rejects explicit null for conversation title."""
    with pytest.raises(ValidationError):
        ConversationUpdate(title=None)


def test_update_conversation_rejects_empty_and_whitespace_title():
    """Test schema rejects empty or whitespace-only update titles."""
    with pytest.raises(ValidationError):
        ConversationUpdate(title="")

    with pytest.raises(ValidationError):
        ConversationUpdate(title="   ")


def test_update_conversation_not_found_raises_exception(
    service: ConversationService,
    db_session: Session,
):
    """Test updating a nonexistent conversation raises ConversationNotFoundError."""
    with pytest.raises(ConversationNotFoundError):
        service.update_conversation(
            db_session,
            "nonexistent_id",
            ConversationUpdate(title="New Title"),
        )


def test_delete_conversation_success(service: ConversationService, db_session: Session):
    """Test deleting an existing conversation removes it completely."""
    conv = service.create_conversation(db_session, ConversationCreate(title="To Delete"))
    service.delete_conversation(db_session, conv.id)

    with pytest.raises(ConversationNotFoundError):
        service.get_conversation(db_session, conv.id)


def test_delete_conversation_not_found_raises_exception(
    service: ConversationService,
    db_session: Session,
):
    """Test deleting a nonexistent conversation raises ConversationNotFoundError."""
    with pytest.raises(ConversationNotFoundError):
        service.delete_conversation(db_session, "nonexistent_id")


# ---------------------------------------------------------------------------
# Document Association Tests
# ---------------------------------------------------------------------------


def test_attach_document_success(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Test attaching an existing document creates a conversation-document association."""
    conv = service.create_conversation(db_session)
    assoc = service.attach_document(db_session, conv.id, sample_document.id)

    assert assoc.conversation_id == conv.id
    assert assoc.document_id == sample_document.id
    assert assoc.attached_at is not None


def test_attach_document_idempotent_duplicate_returns_existing(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Test attaching an already-attached document is idempotent and does not error."""
    conv = service.create_conversation(db_session)
    assoc1 = service.attach_document(db_session, conv.id, sample_document.id)
    assoc2 = service.attach_document(db_session, conv.id, sample_document.id)

    assert assoc1.conversation_id == assoc2.conversation_id
    assert assoc1.document_id == assoc2.document_id

    # Verify no duplicate rows in conversation_documents
    detail = service.get_conversation(db_session, conv.id)
    assert detail.document_count == 1


def test_attach_document_rejects_pending_status(
    service: ConversationService,
    db_session: Session,
):
    """Verify that attaching a document with pending indexing status raises DocumentNotIndexedError."""
    conv = service.create_conversation(db_session)
    pending_doc = DocumentModel(
        id=uuid.uuid4().hex,
        title="Pending Doc",
        filename="pending.pdf",
        stored_filename=f"{uuid.uuid4().hex}.pdf",
        file_path="/fake/path.pdf",
        file_size=1024,
        content_type="application/pdf",
        processing_status="pending",
        indexing_status="pending",
        total_pages=0,
        total_chunks=0,
    )
    db_session.add(pending_doc)
    db_session.commit()

    with pytest.raises(DocumentNotIndexedError) as exc_info:
        service.attach_document(db_session, conv.id, pending_doc.id)
    assert "pending" in str(exc_info.value).lower()
    assert "successfully indexed" in str(exc_info.value).lower()


def test_attach_document_rejects_failed_status(
    service: ConversationService,
    db_session: Session,
):
    """Verify that attaching a document with failed indexing status raises DocumentNotIndexedError."""
    conv = service.create_conversation(db_session)
    failed_doc = DocumentModel(
        id=uuid.uuid4().hex,
        title="Failed Doc",
        filename="failed.pdf",
        stored_filename=f"{uuid.uuid4().hex}.pdf",
        file_path="/fake/path.pdf",
        file_size=1024,
        content_type="application/pdf",
        processing_status="completed",
        indexing_status="failed",
        total_pages=5,
        total_chunks=0,
    )
    db_session.add(failed_doc)
    db_session.commit()

    with pytest.raises(DocumentNotIndexedError) as exc_info:
        service.attach_document(db_session, conv.id, failed_doc.id)
    assert "failed" in str(exc_info.value).lower()
    assert "successfully indexed" in str(exc_info.value).lower()


def test_attach_multiple_documents_to_one_conversation(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Test attaching multiple distinct documents to a single conversation."""
    conv = service.create_conversation(db_session)

    doc2_id = uuid.uuid4().hex
    doc2 = DocumentModel(
        id=doc2_id,
        filename="doc2.pdf",
        stored_filename=f"{doc2_id}.pdf",
        file_path=f"uploads/{doc2_id}.pdf",
        file_size=50000,
        indexing_status="completed",
    )
    db_session.add(doc2)
    db_session.commit()

    service.attach_document(db_session, conv.id, sample_document.id)
    service.attach_document(db_session, conv.id, doc2.id)

    detail = service.get_conversation(db_session, conv.id)
    assert detail.document_count == 2
    attached_ids = {d.id for d in detail.documents}
    assert attached_ids == {sample_document.id, doc2.id}


def test_attach_one_document_to_multiple_conversations(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Test that a single reusable document can be attached to multiple independent conversations."""
    conv1 = service.create_conversation(db_session, ConversationCreate(title="Conv 1"))
    conv2 = service.create_conversation(db_session, ConversationCreate(title="Conv 2"))

    service.attach_document(db_session, conv1.id, sample_document.id)
    service.attach_document(db_session, conv2.id, sample_document.id)

    d1 = service.get_conversation(db_session, conv1.id)
    d2 = service.get_conversation(db_session, conv2.id)

    assert d1.document_count == 1
    assert d2.document_count == 1
    assert d1.documents[0].id == sample_document.id
    assert d2.documents[0].id == sample_document.id


def test_attach_document_nonexistent_conversation_raises_exception(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Test attaching to a nonexistent conversation raises ConversationNotFoundError."""
    with pytest.raises(ConversationNotFoundError):
        service.attach_document(db_session, "nonexistent_conv", sample_document.id)


def test_attach_document_nonexistent_document_raises_exception(
    service: ConversationService,
    db_session: Session,
):
    """Test attaching a nonexistent document raises DocumentNotFoundError."""
    conv = service.create_conversation(db_session)
    with pytest.raises(DocumentNotFoundError):
        service.attach_document(db_session, conv.id, "nonexistent_doc")


def test_detach_document_success(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Test detaching an attached document removes the association."""
    conv = service.create_conversation(db_session)
    service.attach_document(db_session, conv.id, sample_document.id)

    service.detach_document(db_session, conv.id, sample_document.id)

    detail = service.get_conversation(db_session, conv.id)
    assert detail.document_count == 0
    assert detail.documents == []


def test_detach_document_nonexistent_association_raises_exception(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Test detaching an unattached document raises AssociationNotFoundError."""
    conv = service.create_conversation(db_session)
    with pytest.raises(AssociationNotFoundError):
        service.detach_document(db_session, conv.id, sample_document.id)


# ---------------------------------------------------------------------------
# Message & Citation Tests (Strict Isolation)
# ---------------------------------------------------------------------------


def test_create_message_validates_role_and_content(
    service: ConversationService,
    db_session: Session,
):
    """Test message creation enforces role and non-empty content."""
    conv = service.create_conversation(db_session)

    # Valid message
    msg = service.create_message(db_session, conv.id, role="user", content="Explain RAG")
    assert msg.id is not None
    assert msg.role == "user"
    assert msg.content == "Explain RAG"

    # Invalid role
    with pytest.raises(InvalidConversationDataError):
        service.create_message(db_session, conv.id, role="admin", content="Hello")

    # Empty content
    with pytest.raises(InvalidConversationDataError):
        service.create_message(db_session, conv.id, role="user", content="   ")

    # Negative chunk count
    with pytest.raises(InvalidConversationDataError):
        service.create_message(
            db_session,
            conv.id,
            role="assistant",
            content="Answer",
            retrieved_chunks_count=-1,
        )


def test_create_citation_validates_page_and_foreign_keys(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Test citation creation validates page >= 1 and existing keys."""
    conv = service.create_conversation(db_session)
    service.attach_document(db_session, conv.id, sample_document.id)
    msg = service.create_message(db_session, conv.id, role="assistant", content="Answer with citation")

    # Valid citation
    cit = service.create_citation(
        db_session,
        message_id=msg.id,
        document_id=sample_document.id,
        source_id="S1",
        document_name=sample_document.filename,
        page_number=3,
        chunk_id=f"{sample_document.id}_p3_c0",
        excerpt="Machine learning involves pattern recognition.",
    )
    assert cit.id is not None
    assert cit.page_number == 3
    assert cit.source_id == "S1"

    # Invalid page number < 1
    with pytest.raises(InvalidConversationDataError):
        service.create_citation(
            db_session,
            message_id=msg.id,
            document_id=sample_document.id,
            source_id="S1",
            document_name="doc.pdf",
            page_number=0,
            chunk_id="chunk_0",
            excerpt="Quote",
        )


def test_create_citation_strict_isolation_rejects_unattached_document(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Test STRICT CITATION ISOLATION: A citation is rejected if the document is not attached to the message's conversation."""
    conv1 = service.create_conversation(db_session, ConversationCreate(title="Conv 1"))
    conv2 = service.create_conversation(db_session, ConversationCreate(title="Conv 2"))

    # Attach document to conv2 ONLY
    service.attach_document(db_session, conv2.id, sample_document.id)

    # Message belongs to conv1
    msg1 = service.create_message(db_session, conv1.id, role="assistant", content="Answer in conv1")

    # Attempting to cite sample_document in conv1 message must be REJECTED because it's not attached to conv1!
    with pytest.raises(InvalidConversationDataError) as exc_info:
        service.create_citation(
            db_session,
            message_id=msg1.id,
            document_id=sample_document.id,
            source_id="S1",
            document_name=sample_document.filename,
            page_number=1,
            chunk_id=f"{sample_document.id}_p1_c0",
            excerpt="Excerpt text",
        )
    assert "not attached to conversation" in str(exc_info.value)


def test_get_conversation_messages_chronological_order_and_pagination(
    service: ConversationService,
    db_session: Session,
):
    """Test messages are returned in chronological order and pagination works correctly."""
    conv = service.create_conversation(db_session)

    m1 = service.create_message(db_session, conv.id, role="user", content="Msg 1")
    time.sleep(0.005)
    m2 = service.create_message(db_session, conv.id, role="assistant", content="Msg 2")
    time.sleep(0.005)
    m3 = service.create_message(db_session, conv.id, role="user", content="Msg 3")

    messages, total = service.get_conversation_messages(db_session, conv.id, skip=0, limit=2)
    assert total == 3
    assert len(messages) == 2
    assert messages[0].content == "Msg 1"
    assert messages[1].content == "Msg 2"

    messages_p2, total2 = service.get_conversation_messages(db_session, conv.id, skip=2, limit=2)
    assert total2 == 3
    assert len(messages_p2) == 1
    assert messages_p2[0].content == "Msg 3"


def test_get_conversation_messages_includes_citations_without_cross_talk(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Test that message citations are eager-loaded and scoped only to the correct message."""
    conv1 = service.create_conversation(db_session, ConversationCreate(title="Conv 1"))
    conv2 = service.create_conversation(db_session, ConversationCreate(title="Conv 2"))

    service.attach_document(db_session, conv1.id, sample_document.id)

    m1 = service.create_message(db_session, conv1.id, role="assistant", content="Answer with S1")
    service.create_citation(
        db_session,
        message_id=m1.id,
        document_id=sample_document.id,
        source_id="S1",
        document_name=sample_document.filename,
        page_number=5,
        chunk_id=f"{sample_document.id}_p5_c0",
        excerpt="Citation excerpt",
    )

    m2 = service.create_message(db_session, conv2.id, role="assistant", content="Answer in conv2")

    # Fetch conv1 messages
    conv1_messages, _ = service.get_conversation_messages(db_session, conv1.id)
    assert len(conv1_messages) == 1
    assert len(conv1_messages[0].citations) == 1
    assert conv1_messages[0].citations[0].chunk_id == f"{sample_document.id}_p5_c0"

    # Fetch conv2 messages: must NOT see conv1's message or citation
    conv2_messages, _ = service.get_conversation_messages(db_session, conv2.id)
    assert len(conv2_messages) == 1
    assert len(conv2_messages[0].citations) == 0


# ---------------------------------------------------------------------------
# Data Safety & Cascade Enforcement Tests
# ---------------------------------------------------------------------------


def test_safe_cascades_delete_conversation_preserves_reusable_documents(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Verify that deleting a conversation cascades to messages, citations, and associations, while leaving DocumentModel completely intact."""
    conv = service.create_conversation(db_session, ConversationCreate(title="Session to Delete"))
    service.attach_document(db_session, conv.id, sample_document.id)

    msg = service.create_message(db_session, conv.id, role="assistant", content="To be deleted")
    service.create_citation(
        db_session,
        message_id=msg.id,
        document_id=sample_document.id,
        source_id="S1",
        document_name=sample_document.filename,
        page_number=1,
        chunk_id="chunk_1",
        excerpt="Citation excerpt",
    )

    conv_id = conv.id
    msg_id = msg.id
    doc_id = sample_document.id

    # Verify rows exist before deletion
    assert db_session.get(ConversationModel, conv_id) is not None
    assert db_session.get(MessageModel, msg_id) is not None
    assert db_session.get(ConversationDocumentModel, (conv_id, doc_id)) is not None

    # Delete conversation
    service.delete_conversation(db_session, conv_id)

    # 1. Verify conversation is gone
    assert db_session.get(ConversationModel, conv_id) is None

    # 2. Verify messages and citations were cascade-deleted
    assert db_session.get(MessageModel, msg_id) is None
    citation_rows = db_session.query(CitationModel).filter(CitationModel.message_id == msg_id).all()
    assert citation_rows == []

    # 3. Verify association row was cascade-deleted
    assert db_session.get(ConversationDocumentModel, (conv_id, doc_id)) is None

    # 4. CRUCIAL: Verify reusable document STILL EXISTS in the library!
    preserved_doc = db_session.get(DocumentModel, doc_id)
    assert preserved_doc is not None
    assert preserved_doc.filename == "intro_ml.pdf"


def test_detach_document_preserves_underlying_document_record(
    service: ConversationService,
    db_session: Session,
    sample_document: DocumentModel,
):
    """Verify that detaching a document removes only the association link, leaving the document in the library."""
    conv = service.create_conversation(db_session)
    service.attach_document(db_session, conv.id, sample_document.id)

    # Detach document
    service.detach_document(db_session, conv.id, sample_document.id)

    # Association is removed
    assert db_session.get(ConversationDocumentModel, (conv.id, sample_document.id)) is None

    # Document remains intact in library
    doc_in_db = db_session.get(DocumentModel, sample_document.id)
    assert doc_in_db is not None
    assert doc_in_db.id == sample_document.id


# ---------------------------------------------------------------------------
# Stage 3.2A: Title Generation and Automatic Turn Title Tests
# ---------------------------------------------------------------------------


def test_generate_conversation_title_greetings():
    """Verify that pure greetings and polite acknowledgements produce 'General Inquiry'."""
    from app.services.conversation_service import generate_conversation_title

    assert generate_conversation_title("hi") == "General Inquiry"
    assert generate_conversation_title("hello") == "General Inquiry"
    assert generate_conversation_title("hi how are you doing") == "General Inquiry"
    assert generate_conversation_title("hello how are you") == "General Inquiry"
    assert generate_conversation_title("good morning") == "General Inquiry"
    assert generate_conversation_title("good evening!") == "General Inquiry"
    assert generate_conversation_title("thanks") == "General Inquiry"
    assert generate_conversation_title("thank you very much") == "General Inquiry" or generate_conversation_title("thank you") == "General Inquiry"


def test_generate_conversation_title_academic_questions():
    """Verify that questions have question filler prefixes stripped and are cleanly capitalized."""
    from app.services.conversation_service import generate_conversation_title

    assert generate_conversation_title("what is dynamic programming?") == "Dynamic programming"
    assert generate_conversation_title("can you explain neural networks") == "Neural networks"
    assert generate_conversation_title("how does backpropagation work") == "Backpropagation work"
    assert generate_conversation_title("hi, explain vectors from my PDF") == "Vectors from my PDF"
    assert generate_conversation_title("hello, summarize chapter 2") == "Chapter 2"
    assert generate_conversation_title("   ") == "New Chat"


def test_generate_conversation_title_length_capping():
    """Verify that very long queries are capped to at most 6 words and at most 40 characters."""
    from app.services.conversation_service import generate_conversation_title

    long_q = "explain the intricate details of distributed consensus algorithms like Raft and Paxos in modern cloud databases"
    title = generate_conversation_title(long_q)
    assert len(title) <= 40
    assert title.endswith("...")


def test_persist_conversation_turn_auto_generates_title_on_default_title(
    service: ConversationService,
    db_session: Session,
):
    """Verify that a conversation with the default title 'New Study Session' gets an auto-generated title on turn 1."""
    conv = service.create_conversation(db_session)
    assert conv.title == "New Study Session"

    # Persist first turn
    service.persist_conversation_turn(
        db=db_session,
        conversation_id=conv.id,
        user_question="What is dynamic programming?",
        assistant_answer="Dynamic programming solves subproblems.",
        citations=[],
        insufficient_evidence=False,
        retrieved_chunks_count=0,
    )

    db_session.refresh(conv)
    assert conv.title == "Dynamic programming"


def test_persist_conversation_turn_preserves_manually_renamed_title(
    service: ConversationService,
    db_session: Session,
):
    """Verify that a conversation with a custom or manually renamed title is NOT overwritten on turn 1."""
    conv = service.create_conversation(db_session, ConversationCreate(title="Algorithms Exam Prep"))
    assert conv.title == "Algorithms Exam Prep"

    # Persist turn
    service.persist_conversation_turn(
        db=db_session,
        conversation_id=conv.id,
        user_question="What is dynamic programming?",
        assistant_answer="Dynamic programming solves subproblems.",
        citations=[],
        insufficient_evidence=False,
        retrieved_chunks_count=0,
    )

    db_session.refresh(conv)
    assert conv.title == "Algorithms Exam Prep"


def test_persist_conversation_turn_does_not_overwrite_on_subsequent_turns(
    service: ConversationService,
    db_session: Session,
):
    """Verify that subsequent turns do NOT alter the conversation title once set."""
    conv = service.create_conversation(db_session)
    assert conv.title == "New Study Session"

    # Turn 1
    service.persist_conversation_turn(
        db=db_session,
        conversation_id=conv.id,
        user_question="What is dynamic programming?",
        assistant_answer="Answer 1",
        citations=[],
    )
    db_session.refresh(conv)
    assert conv.title == "Dynamic programming"

    # Turn 2 with completely different question
    service.persist_conversation_turn(
        db=db_session,
        conversation_id=conv.id,
        user_question="Explain graph theory",
        assistant_answer="Answer 2",
        citations=[],
    )
    db_session.refresh(conv)
    # Title must remain "Dynamic programming"
    assert conv.title == "Dynamic programming"


# ---------------------------------------------------------------------------
# Phase 4.1: Conversation History Retrieval Tests
# ---------------------------------------------------------------------------


def test_get_recent_conversation_history_empty_conversation(
    service: ConversationService,
    db_session: Session,
):
    """Empty conversation returns an empty list."""
    conv = service.create_conversation(db_session)
    history = service.get_recent_conversation_history(db_session, conv.id)
    assert history == []
    assert isinstance(history, list)


def test_get_recent_conversation_history_fewer_than_limit(
    service: ConversationService,
    db_session: Session,
):
    """Conversations with fewer messages than limit return all messages in chronological order."""
    conv = service.create_conversation(db_session)

    # Add 1 turn (2 messages)
    service.persist_conversation_turn(
        db=db_session,
        conversation_id=conv.id,
        user_question="What is an operating system?",
        assistant_answer="An OS manages hardware and software resources.",
        citations=[],
    )

    history = service.get_recent_conversation_history(db_session, conv.id, limit=6)
    assert len(history) == 2
    assert all(isinstance(turn, ConversationTurn) for turn in history)

    # Verify chronological order: user first, assistant second
    assert history[0].role == "user"
    assert history[0].content == "What is an operating system?"
    assert history[1].role == "assistant"
    assert history[1].content == "An OS manages hardware and software resources."


def test_get_recent_conversation_history_more_than_limit(
    service: ConversationService,
    db_session: Session,
):
    """Conversations with more messages than limit return strictly the latest N messages chronologically."""
    conv = service.create_conversation(db_session)

    # Persist 5 turns = 10 messages
    for i in range(1, 6):
        service.persist_conversation_turn(
            db=db_session,
            conversation_id=conv.id,
            user_question=f"Question {i}",
            assistant_answer=f"Answer {i}",
            citations=[],
        )

    # Query with default limit of 6 (should get turns 3, 4, 5)
    history = service.get_recent_conversation_history(db_session, conv.id, limit=6)
    assert len(history) == 6

    expected_contents = [
        "Question 3", "Answer 3",
        "Question 4", "Answer 4",
        "Question 5", "Answer 5",
    ]
    actual_contents = [turn.content for turn in history]
    assert actual_contents == expected_contents

    # Verify roles alternate user/assistant
    expected_roles = ["user", "assistant", "user", "assistant", "user", "assistant"]
    assert [turn.role for turn in history] == expected_roles


def test_get_recent_conversation_history_deterministic_ordering_same_timestamp(
    service: ConversationService,
    db_session: Session,
):
    """Deterministic ordering when messages have identical timestamps using id tie-breaker."""
    conv = service.create_conversation(db_session)
    fixed_time = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)

    # Insert messages manually with identical timestamps and deterministic IDs
    m1 = MessageModel(
        id="msg_01",
        conversation_id=conv.id,
        role="user",
        content="First message",
        created_at=fixed_time,
    )
    m2 = MessageModel(
        id="msg_02",
        conversation_id=conv.id,
        role="assistant",
        content="Second message",
        created_at=fixed_time,
    )
    m3 = MessageModel(
        id="msg_03",
        conversation_id=conv.id,
        role="user",
        content="Third message",
        created_at=fixed_time,
    )
    m4 = MessageModel(
        id="msg_04",
        conversation_id=conv.id,
        role="assistant",
        content="Fourth message",
        created_at=fixed_time,
    )
    db_session.add_all([m1, m2, m3, m4])
    db_session.commit()

    # Query with limit=2 (should get m3, m4 in chronological order)
    history = service.get_recent_conversation_history(db_session, conv.id, limit=2)
    assert len(history) == 2
    assert history[0].content == "Third message"
    assert history[1].content == "Fourth message"


def test_get_recent_conversation_history_strict_isolation_across_conversations(
    service: ConversationService,
    db_session: Session,
):
    """Messages from conversation B are never returned when retrieving history for conversation A."""
    conv_a = service.create_conversation(db_session)
    conv_b = service.create_conversation(db_session)

    service.persist_conversation_turn(
        db=db_session,
        conversation_id=conv_a.id,
        user_question="Question for Conv A",
        assistant_answer="Answer for Conv A",
        citations=[],
    )
    service.persist_conversation_turn(
        db=db_session,
        conversation_id=conv_b.id,
        user_question="Question for Conv B",
        assistant_answer="Answer for Conv B",
        citations=[],
    )

    history_a = service.get_recent_conversation_history(db_session, conv_a.id)
    assert len(history_a) == 2
    assert history_a[0].content == "Question for Conv A"
    assert history_a[1].content == "Answer for Conv A"

    history_b = service.get_recent_conversation_history(db_session, conv_b.id)
    assert len(history_b) == 2
    assert history_b[0].content == "Question for Conv B"
    assert history_b[1].content == "Answer for Conv B"


def test_get_recent_conversation_history_nonexistent_conversation_raises_404(
    service: ConversationService,
    db_session: Session,
):
    """Nonexistent conversation ID raises ConversationNotFoundError."""
    nonexistent_id = uuid.uuid4().hex
    with pytest.raises(ConversationNotFoundError) as exc_info:
        service.get_recent_conversation_history(db_session, nonexistent_id)
    assert nonexistent_id in str(exc_info.value)


def test_get_recent_conversation_history_custom_limit(
    service: ConversationService,
    db_session: Session,
):
    """Custom limit (e.g., limit=2) works as expected."""
    conv = service.create_conversation(db_session)

    for i in range(1, 4):
        service.persist_conversation_turn(
            db=db_session,
            conversation_id=conv.id,
            user_question=f"Q{i}",
            assistant_answer=f"A{i}",
            citations=[],
        )

    history = service.get_recent_conversation_history(db_session, conv.id, limit=2)
    assert len(history) == 2
    assert history[0].content == "Q3"
    assert history[1].content == "A3"


def test_get_recent_conversation_history_invalid_limit_raises_error(
    service: ConversationService,
    db_session: Session,
):
    """Limits <= 0 or invalid types raise InvalidConversationDataError."""
    conv = service.create_conversation(db_session)

    with pytest.raises(InvalidConversationDataError):
        service.get_recent_conversation_history(db_session, conv.id, limit=0)

    with pytest.raises(InvalidConversationDataError):
        service.get_recent_conversation_history(db_session, conv.id, limit=-5)

    with pytest.raises(InvalidConversationDataError):
        service.get_recent_conversation_history(db_session, conv.id, limit=True)

    with pytest.raises(InvalidConversationDataError):
        service.get_recent_conversation_history(db_session, conv.id, limit="three")



