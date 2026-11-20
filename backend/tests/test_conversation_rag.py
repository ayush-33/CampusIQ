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
from app.rag.prompts import INSUFFICIENT_EVIDENCE_PHRASE
from app.schemas.answer import AskResponse, CitationItem
from app.schemas.conversation import ConversationTurn
from app.schemas.retrieval import SearchResponse, SearchResultItem
from app.services.answer_generation_service import (
    AnswerGenerationService,
    GeminiTimeoutError,
    get_answer_generation_service,
)
from app.services.conversation_service import ConversationService
from app.services.query_rewriter_service import QueryRewriterService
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

    def mock_generate_answer(self, req, conversation_history=None):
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

    def mock_gen(self, req, conversation_history=None):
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

    def mock_fail(self, req, conversation_history=None):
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
    def mock_gen_and_detach(self, req, conversation_history=None):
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

    def mock_gen(self, req, conversation_history=None):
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

    def mock_gen(self, req, conversation_history=None):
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

    def mock_gen(self, req, conversation_history=None):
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

    def mock_gen(self, req, conversation_history=None):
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

    def mock_gen(self, req, conversation_history=None):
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


# ===========================================================================
# Phase 4.1: Conversation History Integration Tests
# ===========================================================================


def test_ask_conversation_forwards_history_to_answer_generation(
    client, test_db: Session, sample_docs, monkeypatch
):
    """POST /api/ask retrieves recent conversation history and passes it to generate_answer."""
    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="History Test Session")
    test_db.add(conv)
    test_db.commit()

    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    conv_service = ConversationService()
    # Add 2 existing turns (4 messages)
    conv_service.persist_conversation_turn(
        db=test_db,
        conversation_id=conv.id,
        user_question="What is CPU scheduling?",
        assistant_answer="CPU scheduling allocates CPU time to processes.",
        citations=[],
    )
    conv_service.persist_conversation_turn(
        db=test_db,
        conversation_id=conv.id,
        user_question="What is preemptive scheduling?",
        assistant_answer="Preemptive scheduling can interrupt running processes.",
        citations=[],
    )

    captured_kwargs = {}

    def mock_gen(self, req, conversation_history=None):
        captured_kwargs["conversation_history"] = conversation_history
        return AskResponse(
            question=req.question,
            answer="Round-robin is preemptive [S1].",
            citations=[
                CitationItem(
                    source_id="S1",
                    document_id=doc_a.id,
                    document_name=doc_a.filename,
                    page_number=5,
                    chunk_id=f"{doc_a.id}_c5",
                    excerpt="Round robin.",
                )
            ],
            retrieved_chunks_count=1,
            insufficient_evidence=False,
        )

    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen)

    response = client.post(
        "/api/ask",
        json={
            "question": "Give an example of preemptive scheduling.",
            "conversation_id": conv.id,
        },
    )

    assert response.status_code == 200
    history = captured_kwargs.get("conversation_history")
    assert history is not None
    assert len(history) == 4
    assert all(isinstance(turn, ConversationTurn) for turn in history)

    # Verify chronological ordering
    assert history[0].role == "user"
    assert history[0].content == "What is CPU scheduling?"
    assert history[1].role == "assistant"
    assert history[1].content == "CPU scheduling allocates CPU time to processes."
    assert history[2].role == "user"
    assert history[2].content == "What is preemptive scheduling?"
    assert history[3].role == "assistant"
    assert history[3].content == "Preemptive scheduling can interrupt running processes."

    # Crucial check: current question must NOT be in the retrieved history
    assert "Give an example of preemptive scheduling." not in [turn.content for turn in history]

    # After completion, verify 6 messages exist in DB (2 original turns + 1 new turn)
    messages = list(
        test_db.scalars(
            select(MessageModel)
            .where(MessageModel.conversation_id == conv.id)
            .order_by(MessageModel.created_at.asc(), MessageModel.id.asc())
        ).all()
    )
    assert len(messages) == 6
    assert messages[-2].role == "user"
    assert messages[-2].content == "Give an example of preemptive scheduling."
    assert messages[-1].role == "assistant"
    assert messages[-1].content == "Round-robin is preemptive [S1]."


def test_ask_standalone_mode_does_not_pass_conversation_history(
    client, test_db: Session, sample_docs, monkeypatch
):
    """POST /api/ask without conversation_id passes no history to generate_answer."""
    doc_a, _ = sample_docs
    captured_kwargs = {}

    def mock_standalone(self, req, conversation_history=None):
        captured_kwargs["conversation_history"] = conversation_history
        return AskResponse(
            question=req.question,
            answer="Standalone answer.",
            citations=[],
            retrieved_chunks_count=0,
            insufficient_evidence=False,
        )

    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_standalone)

    response = client.post(
        "/api/ask",
        json={"question": "Standalone question without conv."},
    )

    assert response.status_code == 200
    assert captured_kwargs.get("conversation_history") is None


def test_ask_general_tutor_mode_passes_history(
    client, test_db: Session, monkeypatch
):
    """POST /api/ask in general_tutor mode passes conversation_history when conv has 0 docs."""
    conv = ConversationModel(id=uuid.uuid4().hex, title="Tutor Conv")
    test_db.add(conv)
    test_db.commit()

    conv_service = ConversationService()
    conv_service.persist_conversation_turn(
        db=test_db,
        conversation_id=conv.id,
        user_question="Initial question.",
        assistant_answer="Initial answer.",
        citations=[],
    )

    captured_kwargs = {}

    def mock_gen(self, req, conversation_history=None):
        captured_kwargs["conversation_history"] = conversation_history
        return AskResponse(
            question=req.question,
            answer="Tutor answer.",
            citations=[],
            retrieved_chunks_count=0,
            insufficient_evidence=False,
            answer_mode="general_tutor",
        )

    monkeypatch.setattr(AnswerGenerationService, "generate_answer", mock_gen)

    response = client.post(
        "/api/ask",
        json={
            "question": "Followup tutor question.",
            "conversation_id": conv.id,
            "answer_mode": "general_tutor",
        },
    )

    assert response.status_code == 200
    history = captured_kwargs.get("conversation_history")
    assert history is not None
    assert len(history) == 2
    assert history[0].content == "Initial question."
    assert history[1].content == "Initial answer."


def test_ask_greeting_fast_path_does_not_retrieve_history(
    client, test_db: Session, monkeypatch
):
    """Greeting query triggers fast path and skips conversation history retrieval."""
    conv = ConversationModel(id=uuid.uuid4().hex, title="Greeting Conv")
    test_db.add(conv)
    test_db.commit()

    history_called = False

    def spy_get_history(*args, **kwargs):
        nonlocal history_called
        history_called = True
        return []

    monkeypatch.setattr(
        ConversationService,
        "get_recent_conversation_history",
        spy_get_history,
    )

    response = client.post(
        "/api/ask",
        json={
            "question": "Hello",
            "conversation_id": conv.id,
        },
    )

    assert response.status_code == 200
    assert history_called is False


# ===========================================================================
# Phase 4.3: End-to-End Conversational RAG Regression Tests
# ===========================================================================


class _FakeRagGeminiResponse:
    def __init__(self, text: str = ""):
        self.text = text


class _FakeRagGeminiClient:
    def __init__(self, response_text: str = "", side_effect: Exception = None):
        self.models = MagicMock()
        self.side_effect = side_effect
        self.response_text = response_text
        self.calls = []
        self.last_call_args = None

        def _generate(**kwargs):
            self.calls.append(kwargs)
            self.last_call_args = kwargs
            if self.side_effect:
                raise self.side_effect
            return _FakeRagGeminiResponse(self.response_text)

        self.models.generate_content.side_effect = _generate


def _create_search_chunk(
    chunk_id: str,
    document_id: str,
    document_name: str,
    page_number: int,
    text: str,
) -> SearchResultItem:
    return SearchResultItem(
        chunk_id=chunk_id,
        document_id=document_id,
        document_name=document_name,
        page_number=page_number,
        chunk_index=0,
        text=text,
        distance=0.1,
        similarity=0.9,
    )


def test_phase4_3_pronoun_followup_dialogue_context_and_rewritten_retrieval(
    client, test_db: Session, sample_docs
):
    """Scenario 1: Pronoun follow-up receives dialogue context and uses rewritten search query."""
    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="Virtual Memory Session")
    test_db.add(conv)
    test_db.commit()
    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    conv_service = ConversationService()
    conv_service.persist_conversation_turn(
        db=test_db,
        conversation_id=conv.id,
        user_question="What is virtual memory?",
        assistant_answer="Virtual memory provides memory isolation and an abstraction of physical storage.",
        citations=[],
    )

    chunk = _create_search_chunk(
        chunk_id=f"{doc_a.id}_c10",
        document_id=doc_a.id,
        document_name=doc_a.filename,
        page_number=12,
        text="Virtual memory advantages include memory protection and running larger programs.",
    )
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="What are the advantages of virtual memory?",
        results_count=1,
        results=[chunk],
    )
    fake_client = _FakeRagGeminiClient(
        response_text="Virtual memory advantages include memory protection and larger programs [S1]."
    )
    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "What are the advantages of virtual memory?"

    real_service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )
    app.dependency_overrides[get_answer_generation_service] = lambda: real_service

    try:
        response = client.post(
            "/api/ask",
            json={
                "question": "What are its advantages?",
                "conversation_id": conv.id,
            },
        )
        assert response.status_code == 200
        data = response.json()

        # 1. Rewriter received original question and history
        mock_rewriter.rewrite_query.assert_called_once()
        rw_call = mock_rewriter.rewrite_query.call_args
        assert rw_call.kwargs["question"] == "What are its advantages?"
        assert len(rw_call.kwargs["conversation_history"]) == 2

        # 2. Retrieval received rewritten query
        assert mock_retrieval.search.call_args.kwargs["query"] == "What are the advantages of virtual memory?"

        # 3. Gemini prompt received dialogue context and original question
        prompt = fake_client.last_call_args["contents"]
        assert "=== CONVERSATION DIALOGUE CONTEXT ===" in prompt
        assert "User: What is virtual memory?" in prompt
        assert "Assistant: Virtual memory provides memory isolation" in prompt
        assert "=== USER QUESTION ===\nWhat are its advantages?\n=== END OF QUESTION ===" in prompt

        # 4. Response preserves original question
        assert data["question"] == "What are its advantages?"
        assert len(data["citations"]) == 1
        assert data["citations"][0]["source_id"] == "S1"

        # 5. DB persisted new user turn and assistant turn
        messages = list(
            test_db.scalars(
                select(MessageModel)
                .where(MessageModel.conversation_id == conv.id)
                .order_by(MessageModel.created_at.asc())
            ).all()
        )
        assert len(messages) == 4
        assert messages[-2].content == "What are its advantages?"
        assert "Virtual memory advantages include" in messages[-1].content
    finally:
        app.dependency_overrides.pop(get_answer_generation_service, None)


def test_phase4_3_previous_assistant_reference_resolution(
    client, test_db: Session, sample_docs
):
    """Scenario 2: Follow-up referencing earlier assistant response resolves context correctly."""
    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="Page Replacement Session")
    test_db.add(conv)
    test_db.commit()
    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    conv_service = ConversationService()
    conv_service.persist_conversation_turn(
        db=test_db,
        conversation_id=conv.id,
        user_question="What page replacement algorithms exist?",
        assistant_answer="Two prominent algorithms are FIFO and Least Recently Used (LRU) replacement.",
        citations=[],
    )

    chunk = _create_search_chunk(
        chunk_id=f"{doc_a.id}_c20",
        document_id=doc_a.id,
        document_name=doc_a.filename,
        page_number=24,
        text="LRU replacement replaces the page that has not been referenced for the longest period.",
    )
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Explain LRU page replacement algorithm",
        results_count=1,
        results=[chunk],
    )
    fake_client = _FakeRagGeminiClient(
        response_text="LRU page replacement discards the least recently referenced frame [S1]."
    )
    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "Explain LRU page replacement algorithm"

    real_service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )
    app.dependency_overrides[get_answer_generation_service] = lambda: real_service

    try:
        response = client.post(
            "/api/ask",
            json={
                "question": "Can you explain the second mechanism you mentioned?",
                "conversation_id": conv.id,
            },
        )
        assert response.status_code == 200
        data = response.json()

        prompt = fake_client.last_call_args["contents"]
        # Assistant's previous explanation is present for reference resolution
        assert "Assistant: Two prominent algorithms are FIFO and Least Recently Used (LRU) replacement." in prompt
        assert "=== USER QUESTION ===\nCan you explain the second mechanism you mentioned?\n=== END OF QUESTION ===" in prompt
        assert data["question"] == "Can you explain the second mechanism you mentioned?"
        assert len(data["citations"]) == 1
    finally:
        app.dependency_overrides.pop(get_answer_generation_service, None)


def test_phase4_3_multi_turn_conversation_chronological_continuity(
    client, test_db: Session, sample_docs
):
    """Scenario 3: Multi-turn conversation preserves chronological ordering across 3+ exchanges."""
    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="OS Multi-turn Session")
    test_db.add(conv)
    test_db.commit()
    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    conv_service = ConversationService()
    conv_service.persist_conversation_turn(
        db=test_db,
        conversation_id=conv.id,
        user_question="Turn 1: What is a process?",
        assistant_answer="Turn 1: A process is a program in execution.",
        citations=[],
    )
    conv_service.persist_conversation_turn(
        db=test_db,
        conversation_id=conv.id,
        user_question="Turn 2: What is a thread?",
        assistant_answer="Turn 2: A thread is a lightweight unit of execution within a process.",
        citations=[],
    )
    conv_service.persist_conversation_turn(
        db=test_db,
        conversation_id=conv.id,
        user_question="Turn 3: What is context switching?",
        assistant_answer="Turn 3: Context switching saves and restores CPU state across processes.",
        citations=[],
    )

    chunk = _create_search_chunk(
        chunk_id=f"{doc_a.id}_c35",
        document_id=doc_a.id,
        document_name=doc_a.filename,
        page_number=35,
        text="Thread context switching is faster than process context switching due to shared address space.",
    )
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Comparison between process and thread context switching",
        results_count=1,
        results=[chunk],
    )
    fake_client = _FakeRagGeminiClient(
        response_text="Thread context switches avoid changing memory address space maps [S1]."
    )
    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "Comparison between process and thread context switching"

    real_service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )
    app.dependency_overrides[get_answer_generation_service] = lambda: real_service

    try:
        response = client.post(
            "/api/ask",
            json={
                "question": "Turn 4: How does thread switching compare to process switching?",
                "conversation_id": conv.id,
            },
        )
        assert response.status_code == 200
        prompt = fake_client.last_call_args["contents"]

        # Verify all 6 prior messages in chronological order
        idx_u1 = prompt.find("Turn 1: What is a process?")
        idx_a1 = prompt.find("Turn 1: A process is a program in execution.")
        idx_u2 = prompt.find("Turn 2: What is a thread?")
        idx_a2 = prompt.find("Turn 2: A thread is a lightweight unit")
        idx_u3 = prompt.find("Turn 3: What is context switching?")
        idx_a3 = prompt.find("Turn 3: Context switching saves and restores")
        idx_u4 = prompt.find("Turn 4: How does thread switching compare")

        assert idx_u1 < idx_a1 < idx_u2 < idx_a2 < idx_u3 < idx_a3 < idx_u4

        # Total 8 messages in database after Turn 4 commits
        messages = list(
            test_db.scalars(
                select(MessageModel)
                .where(MessageModel.conversation_id == conv.id)
                .order_by(MessageModel.created_at.asc())
            ).all()
        )
        assert len(messages) == 8
    finally:
        app.dependency_overrides.pop(get_answer_generation_service, None)


def test_phase4_3_citation_provenance_strictly_from_retrieved_evidence(
    client, test_db: Session, sample_docs
):
    """Scenario 4: Citations strictly map to retrieved evidence; fabricated tags are rejected."""
    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="Citation Provenance Session")
    test_db.add(conv)
    test_db.commit()
    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    conv_service = ConversationService()
    conv_service.persist_conversation_turn(
        db=test_db,
        conversation_id=conv.id,
        user_question="What is CPU scheduling?",
        assistant_answer="CPU scheduling assigns threads to CPU cores.",
        citations=[],
    )

    chunk = _create_search_chunk(
        chunk_id=f"{doc_a.id}_c40",
        document_id=doc_a.id,
        document_name=doc_a.filename,
        page_number=40,
        text="FCFS scheduling is non-preemptive and simple to implement.",
    )
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="What is FCFS scheduling?",
        results_count=1,
        results=[chunk],
    )
    # LLM outputs valid [S1] plus invalid citations like [Turn 1] or [S99]
    fake_client = _FakeRagGeminiClient(
        response_text="FCFS executes processes in arrival order [S1]. As mentioned previously [Turn 1], it is non-preemptive [S99]."
    )

    real_service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
    )
    app.dependency_overrides[get_answer_generation_service] = lambda: real_service

    try:
        response = client.post(
            "/api/ask",
            json={
                "question": "What is FCFS scheduling?",
                "conversation_id": conv.id,
            },
        )
        assert response.status_code == 200
        data = response.json()

        # Only S1 is accepted; [Turn 1] and [S99] are stripped/rejected
        assert len(data["citations"]) == 1
        assert data["citations"][0]["source_id"] == "S1"
        assert data["citations"][0]["document_id"] == doc_a.id
        assert data["citations"][0]["chunk_id"] == f"{doc_a.id}_c40"

        # Citations persisted in DB also only contain S1
        db_citations = list(test_db.scalars(select(CitationModel)).all())
        assert len(db_citations) == 1
        assert db_citations[0].document_id == doc_a.id
    finally:
        app.dependency_overrides.pop(get_answer_generation_service, None)


def test_phase4_3_insufficient_evidence_despite_prior_discussion(
    client, test_db: Session, sample_docs
):
    """Scenario 5: When PDF lacks evidence for follow-up topic, insufficient-evidence rules apply."""
    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="Quantum Session")
    test_db.add(conv)
    test_db.commit()
    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    conv_service = ConversationService()
    conv_service.persist_conversation_turn(
        db=test_db,
        conversation_id=conv.id,
        user_question="Have you heard of quantum computing?",
        assistant_answer="Yes, quantum computing uses qubits and superposition.",
        citations=[],
    )

    mock_retrieval = MagicMock(spec=RetrievalService)
    # 0 chunks retrieved
    mock_retrieval.search.return_value = SearchResponse(
        query="Shor's algorithm details",
        results_count=0,
        results=[],
    )
    fake_client = _FakeRagGeminiClient(response_text="Should never be called")
    mock_rewriter = MagicMock(spec=QueryRewriterService)
    mock_rewriter.rewrite_query.return_value = "Shor's algorithm details"

    real_service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
        query_rewriter_service=mock_rewriter,
    )
    app.dependency_overrides[get_answer_generation_service] = lambda: real_service

    try:
        response = client.post(
            "/api/ask",
            json={
                "question": "What does this document specifically say about Shor's algorithm?",
                "conversation_id": conv.id,
                "answer_mode": "strict_document",
            },
        )
        assert response.status_code == 200
        data = response.json()

        assert data["insufficient_evidence"] is True
        assert data["answer"] == INSUFFICIENT_EVIDENCE_PHRASE
        assert data["citations"] == []
        assert data["retrieved_chunks_count"] == 0
        assert data["question"] == "What does this document specifically say about Shor's algorithm?"

        # Gemini was NOT called
        assert fake_client.models.generate_content.call_count == 0

        # DB turn is persisted with insufficient_evidence=True
        last_msg = test_db.scalars(
            select(MessageModel)
            .where(MessageModel.conversation_id == conv.id)
            .order_by(MessageModel.created_at.desc())
        ).first()
        assert last_msg.role == "assistant"
        assert last_msg.insufficient_evidence is True
    finally:
        app.dependency_overrides.pop(get_answer_generation_service, None)


def test_phase4_3_multi_document_conversation_preserves_provenance(
    client, test_db: Session, sample_docs
):
    """Scenario 6: Multi-document conversation preserves citations across multiple attached PDFs."""
    doc_a, doc_b = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title="OS and DB Session")
    test_db.add(conv)
    test_db.commit()
    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_b.id))
    test_db.commit()

    conv_service = ConversationService()
    conv_service.persist_conversation_turn(
        db=test_db,
        conversation_id=conv.id,
        user_question="Introductory turn",
        assistant_answer="Introductory response.",
        citations=[],
    )

    chunk_os = _create_search_chunk(
        chunk_id=f"{doc_a.id}_c14",
        document_id=doc_a.id,
        document_name=doc_a.filename,
        page_number=14,
        text="The OS page cache manages page replacement in physical memory.",
    )
    chunk_db = _create_search_chunk(
        chunk_id=f"{doc_b.id}_c33",
        document_id=doc_b.id,
        document_name=doc_b.filename,
        page_number=33,
        text="Database buffer pools cache table pages to minimize disk I/O.",
    )

    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="OS page cache and database buffer pools",
        results_count=2,
        results=[chunk_os, chunk_db],
    )
    fake_client = _FakeRagGeminiClient(
        response_text="OS page cache handles kernel memory [S1], whereas DB buffer pools manage database pages in user space [S2]."
    )

    real_service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
    )
    app.dependency_overrides[get_answer_generation_service] = lambda: real_service

    try:
        response = client.post(
            "/api/ask",
            json={
                "question": "How do database buffer pools interact with OS page cache?",
                "conversation_id": conv.id,
            },
        )
        assert response.status_code == 200
        data = response.json()

        assert len(data["citations"]) == 2
        cit_os = next(c for c in data["citations"] if c["source_id"] == "S1")
        cit_db = next(c for c in data["citations"] if c["source_id"] == "S2")

        assert cit_os["document_id"] == doc_a.id
        assert cit_os["document_name"] == doc_a.filename
        assert cit_os["page_number"] == 14

        assert cit_db["document_id"] == doc_b.id
        assert cit_db["document_name"] == doc_b.filename
        assert cit_db["page_number"] == 33

        # In DB, both citations are committed with foreign keys
        db_cits = list(test_db.scalars(select(CitationModel)).all())
        assert len(db_cits) == 2
        doc_ids_persisted = {c.document_id for c in db_cits}
        assert doc_ids_persisted == {doc_a.id, doc_b.id}
    finally:
        app.dependency_overrides.pop(get_answer_generation_service, None)


@pytest.mark.parametrize("mode", ["strict_document", "document_plus_explanation", "general_tutor"])
def test_phase4_3_all_answer_modes_behave_correctly_with_history(
    client, test_db: Session, sample_docs, mode
):
    """Scenario 7: All 3 answer modes correctly format conversational history and preserve mode rules."""
    doc_a, _ = sample_docs
    conv = ConversationModel(id=uuid.uuid4().hex, title=f"Mode {mode} Session")
    test_db.add(conv)
    test_db.commit()
    test_db.add(ConversationDocumentModel(conversation_id=conv.id, document_id=doc_a.id))
    test_db.commit()

    conv_service = ConversationService()
    conv_service.persist_conversation_turn(
        db=test_db,
        conversation_id=conv.id,
        user_question="Prior question",
        assistant_answer="Prior answer.",
        citations=[],
    )

    chunk = _create_search_chunk(
        chunk_id=f"{doc_a.id}_c55",
        document_id=doc_a.id,
        document_name=doc_a.filename,
        page_number=55,
        text="Mode test chunk content.",
    )
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Mode test query",
        results_count=1,
        results=[chunk],
    )
    fake_client = _FakeRagGeminiClient(
        response_text=f"Mode response for {mode} [S1]."
    )

    real_service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
    )
    app.dependency_overrides[get_answer_generation_service] = lambda: real_service

    try:
        response = client.post(
            "/api/ask",
            json={
                "question": "Mode question",
                "conversation_id": conv.id,
                "answer_mode": mode,
            },
        )
        assert response.status_code == 200
        data = response.json()

        assert data["answer_mode"] == mode
        assert "=== CONVERSATION DIALOGUE CONTEXT ===" in fake_client.last_call_args["contents"]
        assert len(data["citations"]) == 1
        assert data["citations"][0]["source_id"] == "S1"
    finally:
        app.dependency_overrides.pop(get_answer_generation_service, None)


def test_phase4_3_standalone_request_backward_compatibility(
    client, test_db: Session, sample_docs
):
    """Scenario 8: Requests without conversation_id produce no dialogue context or DB persistence."""
    doc_a, _ = sample_docs
    chunk = _create_search_chunk(
        chunk_id=f"{doc_a.id}_c99",
        document_id=doc_a.id,
        document_name=doc_a.filename,
        page_number=99,
        text="Standalone content.",
    )
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Standalone question",
        results_count=1,
        results=[chunk],
    )
    fake_client = _FakeRagGeminiClient(
        response_text="Standalone answer [S1]."
    )

    real_service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=fake_client,
    )
    app.dependency_overrides[get_answer_generation_service] = lambda: real_service

    try:
        response = client.post(
            "/api/ask",
            json={
                "question": "Standalone question",
                "document_id": doc_a.id,
            },
        )
        assert response.status_code == 200
        data = response.json()

        assert data["conversation_id"] is None
        assert "=== CONVERSATION DIALOGUE CONTEXT ===" not in fake_client.last_call_args["contents"]
        assert len(data["citations"]) == 1

        # No messages were saved to the database
        messages = list(test_db.scalars(select(MessageModel)).all())
        assert len(messages) == 0
    finally:
        app.dependency_overrides.pop(get_answer_generation_service, None)






