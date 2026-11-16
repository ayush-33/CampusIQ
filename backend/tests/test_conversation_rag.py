"""Automated integration tests for Conversation-Aware RAG and Message Persistence.

Verifies:
1. Document filter conflict rejection (HTTP 422 when combining conversation_id with document_id/document_ids).
2. Zero attached documents handling (RetrievalService.search is never called, conversational turn is persisted with 0 chunks and explanatory answer, HTTP 200).
3. Conversation scoping and document isolation (retrieval is scoped strictly to attached documents).
4. Atomic persistence (user message, assistant message, and citations are committed together in one transaction).
5. Pre-commit attachment race condition handling (returns HTTP 409 Conflict and rolls back if a cited document is detached mid-flight).
6. Backward compatibility (standalone /api/ask without conversation_id works without database writes).
7. Test database isolation: tests run against an isolated in-memory SQLite database with PRAGMA foreign_keys=ON.
"""

from unittest.mock import MagicMock
import uuid
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.db.database import Base, get_db
from app.main import app
from app.models.citation import CitationModel
from app.models.conversation import ConversationModel
from app.models.conversation_document import ConversationDocumentModel
from app.models.document import DocumentModel
from app.models.message import MessageModel
from app.schemas.answer import AskResponse, CitationItem
from app.services.answer_generation_service import (
    AnswerGenerationService,
    GeminiTimeoutError,
    get_answer_generation_service,
)
from app.services.retrieval_service import RetrievalService, get_retrieval_service


@pytest.fixture
def test_db():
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
def client(test_db):
    """FastAPI TestClient with dependency override for get_db."""
    def override_get_db():
        yield test_db

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def sample_docs(test_db: Session):
    """Create two sample academic documents in SQLite."""
    doc_a = DocumentModel(
        id=uuid.uuid4().hex,
        title="Operating Systems Principles",
        filename="os_principles.pdf",
        stored_filename="stored_os_principles.pdf",
        file_path="/uploads/os_principles.pdf",
        file_size=2048576,
        content_type="application/pdf",
        processing_status="completed",
        indexing_status="completed",
        total_pages=45,
        total_chunks=120,
    )
    doc_b = DocumentModel(
        id=uuid.uuid4().hex,
        title="Database Systems",
        filename="db_systems.pdf",
        stored_filename="stored_db_systems.pdf",
        file_path="/uploads/db_systems.pdf",
        file_size=1048576,
        content_type="application/pdf",
        processing_status="completed",
        indexing_status="completed",
        total_pages=30,
        total_chunks=80,
    )
    test_db.add_all([doc_a, doc_b])
    test_db.commit()
    test_db.refresh(doc_a)
    test_db.refresh(doc_b)
    return doc_a, doc_b


# ===========================================================================
# 1. Document Filter Conflict Tests (Clarification 2)
# ===========================================================================

def test_ask_rejects_conversation_id_combined_with_document_id(client):
    """POST /api/ask rejects request combining conversation_id with document_id with HTTP 422."""
    payload = {
        "question": "What is paging?",
        "conversation_id": "any_conv_id",
        "document_id": "any_doc_id",
    }
    response = client.post("/api/ask", json=payload)
    assert response.status_code == 422
    assert "cannot be combined with conversation_id" in response.json()["detail"]


def test_ask_rejects_conversation_id_combined_with_document_ids(client):
    """POST /api/ask rejects request combining conversation_id with document_ids with HTTP 422."""
    payload = {
        "question": "What is paging?",
        "conversation_id": "any_conv_id",
        "document_ids": ["doc_1", "doc_2"],
    }
    response = client.post("/api/ask", json=payload)
    assert response.status_code == 422
    assert "cannot be combined with conversation_id" in response.json()["detail"]


# ===========================================================================
# 2. Zero Attached Documents Tests (Clarification 1)
# ===========================================================================

def test_ask_zero_attached_documents_never_calls_retrieval_and_persists_turn(
    client, test_db: Session, monkeypatch
):
    """Zero attached documents does NOT call retrieval, persists explanatory turn, returns 200."""
    conv = ConversationModel(id=uuid.uuid4().hex, title="Empty Session")
    test_db.add(conv)
    test_db.commit()

    # Mock retrieval service search to ensure it is NEVER called
    mock_retrieval = MagicMock()
    mock_retrieval.search.side_effect = AssertionError("RetrievalService.search should not be called!")
    monkeypatch.setattr(RetrievalService, "search", mock_retrieval.search)

    response = client.post(
        "/api/ask",
        json={"question": "Explain virtual memory.", "conversation_id": conv.id},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["conversation_id"] == conv.id
    assert "No academic documents are attached" in data["answer"]
    assert data["citations"] == []
    assert data["retrieved_chunks_count"] == 0
    assert data["insufficient_evidence"] is True
    assert data["user_message_id"] is not None
    assert data["assistant_message_id"] is not None

    # Assert RetrievalService.search was NEVER invoked
    assert mock_retrieval.search.call_count == 0

    # Verify both turns are persisted in the database
    user_msg = test_db.get(MessageModel, data["user_message_id"])
    asst_msg = test_db.get(MessageModel, data["assistant_message_id"])
    assert user_msg is not None
    assert user_msg.role == "user"
    assert user_msg.content == "Explain virtual memory."
    assert asst_msg is not None
    assert asst_msg.role == "assistant"
    assert asst_msg.insufficient_evidence is True
    assert asst_msg.retrieved_chunks_count == 0


# ===========================================================================
# 3. Conversation Scoping & Document Isolation
# ===========================================================================

def test_ask_nonexistent_conversation_returns_404(client):
    """POST /api/ask with invalid conversation_id returns 404."""
    response = client.post(
        "/api/ask",
        json={"question": "What is indexing?", "conversation_id": "nonexistent_conv"},
    )
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_ask_scopes_retrieval_exclusively_to_attached_documents(
    client, test_db: Session, sample_docs, monkeypatch
):
    """POST /api/ask passes only attached document IDs to the RAG pipeline."""
    doc_a, doc_b = sample_docs

    # Create conversation and attach only doc_a
    conv = ConversationModel(id=uuid.uuid4().hex, title="OS Study")
    test_db.add(conv)
    test_db.commit()

    assoc = ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id)
    test_db.add(assoc)
    test_db.commit()

    # Mock answer generation service to verify scoped request
    captured_request = {}

    def mock_generate_answer(self, req):
        captured_request["document_ids"] = req.document_ids
        return AskResponse(
            question=req.question,
            answer="Paging divides memory into fixed-size frames [S1].",
            citations=[
                CitationItem(
                    source_id="S1",
                    document_id=doc_a.id,
                    document_name=doc_a.filename,
                    page_number=14,
                    chunk_id=f"{doc_a.id}_chunk_2",
                    excerpt="Paging divides memory into frames.",
                )
            ],
            retrieved_chunks_count=1,
            insufficient_evidence=False,
        )

    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_generate_answer)

    response = client.post(
        "/api/ask",
        json={"question": "What is paging?", "conversation_id": conv.id},
    )

    assert response.status_code == 200
    # Confirm document scoping: only doc_a was passed, NOT doc_b
    assert captured_request["document_ids"] == [doc_a.id]
    assert doc_b.id not in captured_request["document_ids"]

    data = response.json()
    assert data["conversation_id"] == conv.id
    assert len(data["citations"]) == 1
    assert data["citations"][0]["document_id"] == doc_a.id


# ===========================================================================
# 4. Atomic Persistence & Transaction Integrity (Clarification 3)
# ===========================================================================

def test_ask_atomic_persistence_success(client, test_db: Session, sample_docs, monkeypatch):
    """Successful ask atomically saves user message, assistant message, and citations."""
    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="Atomic Turn Conv")
    test_db.add(conv)
    test_db.commit()

    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    def mock_gen(self, req):
        return AskResponse(
            question=req.question,
            answer="Virtual memory is an abstraction [S1].",
            citations=[
                CitationItem(
                    source_id="S1",
                    document_id=doc_a.id,
                    document_name=doc_a.filename,
                    page_number=20,
                    chunk_id=f"{doc_a.id}_c5",
                    excerpt="Virtual memory abstraction.",
                )
            ],
            retrieved_chunks_count=3,
            insufficient_evidence=False,
        )

    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen)

    response = client.post(
        "/api/ask",
        json={"question": "Define virtual memory.", "conversation_id": conv.id},
    )

    assert response.status_code == 200
    data = response.json()

    # Query DB to verify atomic turn
    user_msg = test_db.get(MessageModel, data["user_message_id"])
    asst_msg = test_db.get(MessageModel, data["assistant_message_id"])
    assert user_msg is not None
    assert user_msg.conversation_id == conv.id
    assert user_msg.role == "user"
    assert user_msg.content == "Define virtual memory."

    assert asst_msg is not None
    assert asst_msg.conversation_id == conv.id
    assert asst_msg.role == "assistant"
    assert asst_msg.retrieved_chunks_count == 3
    assert len(asst_msg.citations) == 1
    assert asst_msg.citations[0].document_id == doc_a.id
    assert asst_msg.citations[0].page_number == 20


def test_ask_gemini_failure_persists_zero_records(client, test_db: Session, sample_docs, monkeypatch):
    """Gemini timeout/failure returns 504 and persists zero records in database."""
    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="Failing Conv")
    test_db.add(conv)
    test_db.commit()

    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    def mock_fail(self, req):
        raise GeminiTimeoutError("Request timed out.")

    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_fail)

    response = client.post(
        "/api/ask",
        json={"question": "Will this fail?", "conversation_id": conv.id},
    )

    assert response.status_code == 504

    # Assert no messages or citations were saved in PostgreSQL
    count = test_db.scalar(
        select(MessageModel).where(MessageModel.conversation_id == conv.id)
    )
    assert count is None


# ===========================================================================
# 5. Attachment Race Condition (Clarification 4)
# ===========================================================================

def test_ask_detachment_during_generation_returns_409_and_rolls_back(
    client, test_db: Session, sample_docs, monkeypatch
):
    """If cited document is detached mid-flight, returns HTTP 409 and rolls back completely."""
    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="Race Condition Conv")
    test_db.add(conv)
    test_db.commit()

    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    # Simulate detachment occurring while Gemini is generating answer
    def mock_gen_and_detach(self, req):
        # Detach document from database concurrently
        assoc = test_db.get(ConversationDocumentModel, (conv.id, doc_a.id))
        test_db.delete(assoc)
        test_db.commit()

        return AskResponse(
            question=req.question,
            answer="An answer citing detached document [S1].",
            citations=[
                CitationItem(
                    source_id="S1",
                    document_id=doc_a.id,
                    document_name=doc_a.filename,
                    page_number=10,
                    chunk_id=f"{doc_a.id}_c1",
                    excerpt="Some excerpt.",
                )
            ],
            retrieved_chunks_count=1,
            insufficient_evidence=False,
        )

    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen_and_detach)

    response = client.post(
        "/api/ask",
        json={"question": "Ask during detachment.", "conversation_id": conv.id},
    )

    # Must return 409 Conflict
    assert response.status_code == 409
    assert "Attached documents changed" in response.json()["detail"]

    # Verify atomic rollback: neither user message nor assistant message was persisted
    messages = list(
        test_db.scalars(
            select(MessageModel).where(MessageModel.conversation_id == conv.id)
        ).all()
    )
    assert len(messages) == 0


# ===========================================================================
# 6. Standalone Mode Backward Compatibility
# ===========================================================================

def test_ask_standalone_mode_backward_compatibility(client, test_db: Session, sample_docs, monkeypatch):
    """POST /api/ask without conversation_id works normally and saves zero database records."""
    doc_a, _ = sample_docs

    def mock_standalone(self, req):
        return AskResponse(
            question=req.question,
            answer="Standalone answer [S1].",
            citations=[
                CitationItem(
                    source_id="S1",
                    document_id=doc_a.id,
                    document_name=doc_a.filename,
                    page_number=5,
                    chunk_id=f"{doc_a.id}_c0",
                    excerpt="Standalone excerpt.",
                )
            ],
            retrieved_chunks_count=1,
            insufficient_evidence=False,
        )

    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_standalone)

    response = client.post(
        "/api/ask",
        json={"question": "Standalone question?", "document_id": doc_a.id},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Standalone answer [S1]."
    assert data["conversation_id"] is None
    assert data["user_message_id"] is None
    assert data["assistant_message_id"] is None

    # Verify no messages were persisted
    msg_count = test_db.scalar(select(MessageModel))
    assert msg_count is None


# ===========================================================================
# 7. Additional Concurrency, Multiple Docs & Error Handling Tests
# ===========================================================================

def test_ask_scoped_to_multiple_attached_documents(
    client, test_db: Session, sample_docs, monkeypatch
):
    """POST /api/ask with multiple attached documents passes all IDs to RAG."""
    doc_a, doc_b = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="Multi-Doc Session")
    test_db.add(conv)
    test_db.commit()

    test_db.add_all([
        ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id),
        ConversationDocumentModel(conversation_id=conv.id, document_id=doc_b.id),
    ])
    test_db.commit()

    captured_doc_ids = []

    def mock_gen(self, req):
        captured_doc_ids.extend(req.document_ids or [])
        return AskResponse(
            question=req.question,
            answer="Multi-doc answer [S1] [S2].",
            citations=[
                CitationItem(
                    source_id="S1",
                    document_id=doc_a.id,
                    document_name=doc_a.filename,
                    page_number=1,
                    chunk_id=f"{doc_a.id}_c1",
                    excerpt="From doc A.",
                ),
                CitationItem(
                    source_id="S2",
                    document_id=doc_b.id,
                    document_name=doc_b.filename,
                    page_number=2,
                    chunk_id=f"{doc_b.id}_c2",
                    excerpt="From doc B.",
                ),
            ],
            retrieved_chunks_count=2,
            insufficient_evidence=False,
        )

    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen)

    response = client.post(
        "/api/ask",
        json={"question": "Compare OS and DB.", "conversation_id": conv.id},
    )

    assert response.status_code == 200
    assert doc_a.id in captured_doc_ids
    assert doc_b.id in captured_doc_ids
    assert len(response.json()["citations"]) == 2


def test_ask_database_error_rolls_back_turn(
    client, test_db: Session, sample_docs, monkeypatch
):
    """Database operational failure during persistence triggers 500 and complete rollback."""
    from sqlalchemy.exc import OperationalError
    from app.services.conversation_service import ConversationService

    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="DB Error Conv")
    test_db.add(conv)
    test_db.commit()

    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    def mock_gen(self, req):
        return AskResponse(
            question=req.question,
            answer="Good answer.",
            citations=[],
            retrieved_chunks_count=1,
            insufficient_evidence=False,
        )

    def mock_persist_error(*args, **kwargs):
        raise OperationalError("stmt", {}, Exception("Connection failed"))

    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen)
    monkeypatch.setattr(ConversationService, "persist_conversation_turn", mock_persist_error)

    response = client.post(
        "/api/ask",
        json={"question": "Question that encounters DB error.", "conversation_id": conv.id},
    )

    assert response.status_code == 500
    assert "database error occurred" in response.json()["detail"].lower()

    # Confirm rollback: zero messages saved
    count = test_db.scalar(select(MessageModel).where(MessageModel.conversation_id == conv.id))
    assert count is None


def test_persist_conversation_turn_input_validation(test_db: Session, sample_docs):
    """Direct unit tests for persist_conversation_turn input validations."""
    from app.services.conversation_service import (
        ConversationService,
        InvalidConversationDataError,
        ConversationNotFoundError,
    )

    service = ConversationService()
    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="Validation Conv")
    test_db.add(conv)
    test_db.commit()

    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    # Empty question
    with pytest.raises(InvalidConversationDataError):
        service.persist_conversation_turn(test_db, conv.id, "", "Answer", [])

    # Empty answer
    with pytest.raises(InvalidConversationDataError):
        service.persist_conversation_turn(test_db, conv.id, "Question", "", [])

    # Negative chunk count
    with pytest.raises(InvalidConversationDataError):
        service.persist_conversation_turn(test_db, conv.id, "Question", "Answer", [], retrieved_chunks_count=-1)

    # Nonexistent conversation
    with pytest.raises(ConversationNotFoundError):
        service.persist_conversation_turn(test_db, "nonexistent", "Question", "Answer", [])


# ===========================================================================
# 8. Answer Modes in Conversation RAG (Stage 2)
# ===========================================================================

def test_ask_conversation_general_tutor_mode_without_attached_documents(
    client, test_db: Session, monkeypatch
):
    """POST /api/ask with answer_mode='general_tutor' works in conversations with 0 attached documents."""
    conv = ConversationModel(id=uuid.uuid4().hex, title="Empty Doc Tutor Conv")
    test_db.add(conv)
    test_db.commit()

    captured_reqs = []

    def mock_gen(self, req):
        captured_reqs.append(req)
        return AskResponse(
            question=req.question,
            answer="General tutor explanation of algorithms.",
            citations=[],
            retrieved_chunks_count=0,
            insufficient_evidence=False,
            answer_mode="general_tutor",
        )

    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen)

    response = client.post(
        "/api/ask",
        json={
            "question": "What is an algorithm?",
            "conversation_id": conv.id,
            "answer_mode": "general_tutor",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "General tutor explanation of algorithms."
    assert data["citations"] == []
    assert data["insufficient_evidence"] is False
    assert data["user_message_id"] is not None
    assert data["assistant_message_id"] is not None
    assert data["answer_mode"] == "general_tutor"

    # Verify message persisted in database
    msgs = test_db.scalars(
        select(MessageModel).where(MessageModel.conversation_id == conv.id)
    ).all()
    assert len(msgs) == 2


def test_ask_conversation_forwards_answer_mode_to_scoped_request(
    client, test_db: Session, sample_docs, monkeypatch
):
    """POST /api/ask with attached documents forwards selected answer_mode."""
    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="Scoped Mode Conv")
    test_db.add(conv)
    test_db.commit()

    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    captured_reqs = []

    def mock_gen(self, req):
        captured_reqs.append(req)
        return AskResponse(
            question=req.question,
            answer="### Document Evidence\nDoc [S1].\n\n### Additional AI Explanation\nExplanation.",
            citations=[
                CitationItem(
                    source_id="S1",
                    document_id=doc_a.id,
                    document_name=doc_a.filename,
                    page_number=1,
                    chunk_id=f"{doc_a.id}_c0",
                    excerpt="Sample excerpt.",
                )
            ],
            retrieved_chunks_count=1,
            insufficient_evidence=False,
            answer_mode="document_plus_explanation",
        )

    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen)

    response = client.post(
        "/api/ask",
        json={
            "question": "Explain OS concepts.",
            "conversation_id": conv.id,
            "answer_mode": "document_plus_explanation",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer_mode"] == "document_plus_explanation"
    assert len(captured_reqs) == 1
    assert captured_reqs[0].answer_mode == "document_plus_explanation"


# ---------------------------------------------------------------------------
# Stage 3.2C Conversational Fast Path & Greeting Integration Tests
# ---------------------------------------------------------------------------


def test_ask_conversation_greeting_fast_path_persists_turn_and_sets_general_inquiry_title(
    client, test_db: Session, monkeypatch
):
    """Conversational inquiry in new conversation auto-generates 'General Inquiry' title and persists turn."""
    conv = ConversationModel(id=uuid.uuid4().hex, title="New Study Session")
    test_db.add(conv)
    test_db.commit()

    mock_gen = MagicMock(spec=AnswerGenerationService.generate_answer)
    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen)

    response = client.post(
        "/api/ask",
        json={
            "question": "Hi, how are you doing?",
            "conversation_id": conv.id,
        },
    )

    assert response.status_code == 200
    data = response.json()

    # RAG service must not be invoked
    mock_gen.assert_not_called()

    # Response verification
    assert data["question"] == "Hi, how are you doing?"
    assert "doing well" in data["answer"].lower()
    assert data["citations"] == []
    assert data["retrieved_chunks_count"] == 0
    assert data["insufficient_evidence"] is False
    assert data["conversation_id"] == conv.id
    assert data["user_message_id"] is not None
    assert data["assistant_message_id"] is not None

    # Database state verification
    test_db.refresh(conv)
    assert conv.title == "General Inquiry"

    msgs = test_db.scalars(
        select(MessageModel).where(MessageModel.conversation_id == conv.id).order_by(MessageModel.created_at)
    ).all()
    assert len(msgs) == 2
    assert msgs[0].role == "user"
    assert msgs[0].content == "Hi, how are you doing?"
    assert msgs[1].role == "assistant"
    assert "doing well" in msgs[1].content.lower()

    # Citations must be strictly empty
    cits = test_db.scalars(select(CitationModel)).all()
    assert len(cits) == 0


def test_ask_conversation_greeting_with_zero_documents_returns_greeting(
    client, test_db: Session, monkeypatch
):
    """Greeting in conversation with 0 documents returns greeting, NOT 'No documents attached' error."""
    conv = ConversationModel(id=uuid.uuid4().hex, title="New Study Session")
    test_db.add(conv)
    test_db.commit()

    mock_gen = MagicMock(spec=AnswerGenerationService.generate_answer)
    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen)

    response = client.post(
        "/api/ask",
        json={
            "question": "Hello!",
            "conversation_id": conv.id,
        },
    )

    assert response.status_code == 200
    data = response.json()
    mock_gen.assert_not_called()
    assert "VidyaAI" in data["answer"]
    assert "No academic documents are attached" not in data["answer"]
    assert data["insufficient_evidence"] is False


def test_ask_conversation_greeting_with_documents_preserves_attachments(
    client, test_db: Session, sample_docs, monkeypatch
):
    """Greeting in conversation with attached documents avoids RAG and preserves attachments."""
    doc_a, doc_b = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="OS Study Session")
    test_db.add(conv)
    test_db.commit()

    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_b.id))
    test_db.commit()

    mock_gen = MagicMock(spec=AnswerGenerationService.generate_answer)
    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen)

    response = client.post(
        "/api/ask",
        json={
            "question": "Good morning!",
            "conversation_id": conv.id,
        },
    )

    assert response.status_code == 200
    data = response.json()
    mock_gen.assert_not_called()
    assert data["citations"] == []
    assert data["retrieved_chunks_count"] == 0

    # Documents must remain attached
    attached_docs = test_db.scalars(
        select(ConversationDocumentModel).where(ConversationDocumentModel.conversation_id == conv.id)
    ).all()
    assert len(attached_docs) == 2


def test_ask_conversation_academic_query_with_greeting_prefix_runs_rag(
    client, test_db: Session, sample_docs, monkeypatch
):
    """Academic question with greeting prefix strictly bypasses fast path and invokes RAG."""
    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="Vector Study")
    test_db.add(conv)
    test_db.commit()

    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    called = False

    def mock_gen(self, req):
        nonlocal called
        called = True
        return AskResponse(
            question=req.question,
            answer="Vectors are mathematical quantities [S1].",
            citations=[
                CitationItem(
                    source_id="S1",
                    document_id=doc_a.id,
                    document_name=doc_a.filename,
                    page_number=1,
                    chunk_id=f"{doc_a.id}_c0",
                    excerpt="Vectors have magnitude and direction.",
                )
            ],
            retrieved_chunks_count=1,
            insufficient_evidence=False,
            answer_mode=req.answer_mode or "document_plus_explanation",
        )

    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen)

    response = client.post(
        "/api/ask",
        json={
            "question": "Hi, explain vectors from my PDF.",
            "conversation_id": conv.id,
        },
    )

    assert response.status_code == 200
    assert called is True
    data = response.json()
    assert len(data["citations"]) == 1
    assert data["citations"][0]["document_id"] == doc_a.id


def test_ask_conversation_greeting_preserves_manual_title(
    client, test_db: Session, monkeypatch
):
    """Greeting in a custom/renamed conversation does not overwrite the custom title."""
    conv = ConversationModel(id=uuid.uuid4().hex, title="Advanced Distributed Systems")
    test_db.add(conv)
    test_db.commit()

    mock_gen = MagicMock(spec=AnswerGenerationService.generate_answer)
    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen)

    response = client.post(
        "/api/ask",
        json={
            "question": "Hello",
            "conversation_id": conv.id,
        },
    )

    assert response.status_code == 200
    test_db.refresh(conv)
    assert conv.title == "Advanced Distributed Systems"


def test_ask_conversation_greeting_preserves_strict_document_mode(
    client, test_db: Session, monkeypatch
):
    """Greeting in strict_document mode returns greeting and preserves strict_document mode without error."""
    conv = ConversationModel(id=uuid.uuid4().hex, title="New Study Session")
    test_db.add(conv)
    test_db.commit()

    mock_gen = MagicMock(spec=AnswerGenerationService.generate_answer)
    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen)

    response = client.post(
        "/api/ask",
        json={
            "question": "Hello",
            "conversation_id": conv.id,
            "answer_mode": "strict_document",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer_mode"] == "strict_document"
    assert data["insufficient_evidence"] is False
    assert data["citations"] == []




