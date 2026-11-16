"""Integration tests for Conversation REST API endpoints.

Verifies:
- Conversation CRUD lifecycle (POST, GET, PATCH, DELETE /api/conversations).
- Reusable document attachments and detachments (POST, GET, DELETE /api/conversations/{id}/documents).
- Chronological message history and citation provenance (GET /api/conversations/{id}/messages).
- Error handling, HTTP status codes, and input validation (404, 422, 500).
- Cascade preservation: deleting conversations or detaching documents preserves source DocumentModel records.
- Database isolation: tests run against an in-memory SQLite database with PRAGMA foreign_keys=ON
  without modifying or touching the local PostgreSQL vidyaai database.
"""

from datetime import datetime, timezone
import uuid
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from app.db.database import Base, get_db
from app.main import app
from app.models.citation import CitationModel
from app.models.conversation import ConversationModel
from app.models.conversation_document import ConversationDocumentModel
from app.models.document import DocumentModel
from app.models.message import MessageModel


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
def sample_document(test_db: Session) -> DocumentModel:
    """Create a sample academic document in SQLite."""
    doc = DocumentModel(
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
    test_db.add(doc)
    test_db.commit()
    test_db.refresh(doc)
    return doc


# ===========================================================================
# 1. Conversation Lifecycle & CRUD Tests
# ===========================================================================

def test_create_conversation_explicit_title(client):
    """POST /api/conversations with explicit title creates record."""
    response = client.post("/api/conversations", json={"title": "Algorithms & Complexity"})
    assert response.status_code == 201
    data = response.json()
    assert "id" in data
    assert len(data["id"]) == 32
    assert data["title"] == "Algorithms & Complexity"
    assert data["document_count"] == 0
    assert data["message_count"] == 0
    assert data["documents"] == []


def test_create_conversation_default_title(client):
    """POST /api/conversations with empty payload assigns default title."""
    response = client.post("/api/conversations", json={})
    assert response.status_code == 201
    data = response.json()
    assert data["title"] == "New Study Session"


def test_create_conversation_omitted_payload(client):
    """POST /api/conversations with no request body assigns default title."""
    response = client.post("/api/conversations")
    assert response.status_code == 201
    data = response.json()
    assert data["title"] == "New Study Session"


def test_create_conversation_rejects_empty_and_whitespace_title(client):
    """POST /api/conversations rejects whitespace-only title with 422."""
    response = client.post("/api/conversations", json={"title": "   "})
    assert response.status_code == 422

    response_empty = client.post("/api/conversations", json={"title": ""})
    assert response_empty.status_code == 422


def test_list_conversations_empty(client):
    """GET /api/conversations returns empty envelope when no records exist."""
    response = client.get("/api/conversations")
    assert response.status_code == 200
    data = response.json()
    assert data["conversations"] == []
    assert data["total"] == 0
    assert data["skip"] == 0
    assert data["limit"] == 20


def test_list_conversations_pagination_and_sorting(client):
    """GET /api/conversations respects skip, limit, and updated_at DESC order."""
    client.post("/api/conversations", json={"title": "Session 1"})
    client.post("/api/conversations", json={"title": "Session 2"})
    client.post("/api/conversations", json={"title": "Session 3"})

    response = client.get("/api/conversations?skip=0&limit=2")
    assert response.status_code == 200
    data = response.json()
    assert len(data["conversations"]) == 2
    assert data["total"] == 3
    assert data["skip"] == 0
    assert data["limit"] == 2

    # Second page
    response_p2 = client.get("/api/conversations?skip=2&limit=2")
    assert response_p2.status_code == 200
    data_p2 = response_p2.json()
    assert len(data_p2["conversations"]) == 1
    assert data_p2["total"] == 3


def test_get_conversation_success(client):
    """GET /api/conversations/{id} retrieves existing conversation."""
    create_res = client.post("/api/conversations", json={"title": "Compiler Design"})
    conv_id = create_res.json()["id"]

    get_res = client.get(f"/api/conversations/{conv_id}")
    assert get_res.status_code == 200
    data = get_res.json()
    assert data["id"] == conv_id
    assert data["title"] == "Compiler Design"
    assert data["document_count"] == 0
    assert data["message_count"] == 0
    assert data["documents"] == []


def test_get_conversation_not_found(client):
    """GET /api/conversations/{id} returns 404 for unknown conversation."""
    response = client.get("/api/conversations/nonexistent_conv_id")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_update_conversation_rename(client):
    """PATCH /api/conversations/{id} renames existing conversation."""
    create_res = client.post("/api/conversations", json={"title": "Initial Title"})
    conv_id = create_res.json()["id"]

    patch_res = client.patch(
        f"/api/conversations/{conv_id}",
        json={"title": "Updated Session Title"},
    )
    assert patch_res.status_code == 200
    data = patch_res.json()
    assert data["id"] == conv_id
    assert data["title"] == "Updated Session Title"


def test_update_conversation_rejects_empty_null_title(client):
    """PATCH /api/conversations/{id} rejects empty string or null title with 422."""
    create_res = client.post("/api/conversations", json={"title": "Valid Title"})
    conv_id = create_res.json()["id"]

    res_empty = client.patch(f"/api/conversations/{conv_id}", json={"title": "   "})
    assert res_empty.status_code == 422

    res_null = client.patch(f"/api/conversations/{conv_id}", json={"title": None})
    assert res_null.status_code == 422


def test_update_conversation_not_found(client):
    """PATCH /api/conversations/{id} returns 404 for nonexistent conversation."""
    patch_res = client.patch(
        "/api/conversations/nonexistent_conv_id",
        json={"title": "New Title"},
    )
    assert patch_res.status_code == 404


def test_delete_conversation_success(client):
    """DELETE /api/conversations/{id} removes conversation with 204 No Content."""
    create_res = client.post("/api/conversations", json={"title": "To Delete"})
    conv_id = create_res.json()["id"]

    del_res = client.delete(f"/api/conversations/{conv_id}")
    assert del_res.status_code == 204

    # Verify subsequent GET returns 404
    get_res = client.get(f"/api/conversations/{conv_id}")
    assert get_res.status_code == 404


def test_delete_conversation_not_found(client):
    """DELETE /api/conversations/{id} returns 404 for unknown conversation."""
    del_res = client.delete("/api/conversations/nonexistent_conv_id")
    assert del_res.status_code == 404


# ===========================================================================
# 2. Document Association & Detachment Tests
# ===========================================================================

def test_attach_document_success(client, sample_document):
    """POST /api/conversations/{id}/documents attaches document to conversation."""
    create_res = client.post("/api/conversations", json={"title": "Study Group"})
    conv_id = create_res.json()["id"]

    attach_res = client.post(
        f"/api/conversations/{conv_id}/documents",
        json={"document_id": sample_document.id},
    )
    assert attach_res.status_code == 200
    data = attach_res.json()
    assert data["id"] == sample_document.id
    assert data["filename"] == sample_document.filename
    assert data["total_pages"] == 45
    assert data["total_chunks"] == 120

    # Verify conversation detail reflects the attached document
    conv_res = client.get(f"/api/conversations/{conv_id}")
    assert conv_res.status_code == 200
    conv_data = conv_res.json()
    assert conv_data["document_count"] == 1
    assert len(conv_data["documents"]) == 1
    assert conv_data["documents"][0]["id"] == sample_document.id


def test_attach_document_idempotent_duplicate(client, sample_document):
    """Attaching the same document twice returns 200 without creating duplicates."""
    create_res = client.post("/api/conversations", json={"title": "Idempotency Test"})
    conv_id = create_res.json()["id"]

    res1 = client.post(
        f"/api/conversations/{conv_id}/documents",
        json={"document_id": sample_document.id},
    )
    assert res1.status_code == 200

    res2 = client.post(
        f"/api/conversations/{conv_id}/documents",
        json={"document_id": sample_document.id},
    )
    assert res2.status_code == 200
    assert res2.json()["id"] == sample_document.id

    # Verify document count is still 1
    conv_res = client.get(f"/api/conversations/{conv_id}")
    assert conv_res.json()["document_count"] == 1


def test_attach_document_nonexistent_conversation(client, sample_document):
    """POST /api/conversations/{bad_id}/documents returns 404."""
    attach_res = client.post(
        "/api/conversations/nonexistent_conv/documents",
        json={"document_id": sample_document.id},
    )
    assert attach_res.status_code == 404


def test_attach_document_nonexistent_document(client):
    """POST /api/conversations/{id}/documents returns 404 for unknown document ID."""
    create_res = client.post("/api/conversations")
    conv_id = create_res.json()["id"]

    attach_res = client.post(
        f"/api/conversations/{conv_id}/documents",
        json={"document_id": "nonexistent_doc_id"},
    )
    assert attach_res.status_code == 404


def test_attach_document_pending_returns_400(client, test_db):
    """POST /api/conversations/{id}/documents returns 400 when document indexing is pending."""
    doc_id = uuid.uuid4().hex
    pending_doc = DocumentModel(
        id=doc_id,
        title="Pending PDF",
        filename="pending.pdf",
        stored_filename=f"{doc_id}.pdf",
        file_path=f"/fake/{doc_id}.pdf",
        file_size=2048,
        content_type="application/pdf",
        processing_status="pending",
        indexing_status="pending",
        total_pages=0,
        total_chunks=0,
    )
    test_db.add(pending_doc)
    test_db.commit()

    create_res = client.post("/api/conversations")
    conv_id = create_res.json()["id"]

    attach_res = client.post(
        f"/api/conversations/{conv_id}/documents",
        json={"document_id": doc_id},
    )
    assert attach_res.status_code == 400
    assert "pending" in attach_res.json()["detail"].lower()


def test_attach_document_failed_returns_400(client, test_db):
    """POST /api/conversations/{id}/documents returns 400 when document indexing failed."""
    doc_id = uuid.uuid4().hex
    failed_doc = DocumentModel(
        id=doc_id,
        title="Failed PDF",
        filename="failed.pdf",
        stored_filename=f"{doc_id}.pdf",
        file_path=f"/fake/{doc_id}.pdf",
        file_size=2048,
        content_type="application/pdf",
        processing_status="completed",
        indexing_status="failed",
        total_pages=2,
        total_chunks=0,
    )
    test_db.add(failed_doc)
    test_db.commit()

    create_res = client.post("/api/conversations")
    conv_id = create_res.json()["id"]

    attach_res = client.post(
        f"/api/conversations/{conv_id}/documents",
        json={"document_id": doc_id},
    )
    assert attach_res.status_code == 400
    assert "failed" in attach_res.json()["detail"].lower()


def test_get_attached_documents_success(client, sample_document):
    """GET /api/conversations/{id}/documents lists documents attached to conversation."""
    create_res = client.post("/api/conversations", json={"title": "List Docs Session"})
    conv_id = create_res.json()["id"]

    # Initially empty
    list_empty = client.get(f"/api/conversations/{conv_id}/documents")
    assert list_empty.status_code == 200
    assert list_empty.json() == []

    # Attach document
    client.post(
        f"/api/conversations/{conv_id}/documents",
        json={"document_id": sample_document.id},
    )

    list_with_doc = client.get(f"/api/conversations/{conv_id}/documents")
    assert list_with_doc.status_code == 200
    docs = list_with_doc.json()
    assert len(docs) == 1
    assert docs[0]["id"] == sample_document.id
    assert docs[0]["filename"] == "os_principles.pdf"


def test_get_attached_documents_conversation_not_found(client):
    """GET /api/conversations/{bad_id}/documents returns 404."""
    response = client.get("/api/conversations/bad_conv_id/documents")
    assert response.status_code == 404


def test_detach_document_success(client, sample_document):
    """DELETE /api/conversations/{id}/documents/{doc_id} removes association."""
    create_res = client.post("/api/conversations", json={"title": "Detach Session"})
    conv_id = create_res.json()["id"]

    client.post(
        f"/api/conversations/{conv_id}/documents",
        json={"document_id": sample_document.id},
    )

    # Detach
    detach_res = client.delete(f"/api/conversations/{conv_id}/documents/{sample_document.id}")
    assert detach_res.status_code == 204

    # Verify document is no longer listed in conversation
    conv_res = client.get(f"/api/conversations/{conv_id}")
    assert conv_res.json()["document_count"] == 0
    assert conv_res.json()["documents"] == []


def test_detach_document_unattached_error(client, sample_document):
    """DELETE unattached document returns 404."""
    create_res = client.post("/api/conversations", json={"title": "No Docs Attached"})
    conv_id = create_res.json()["id"]

    detach_res = client.delete(f"/api/conversations/{conv_id}/documents/{sample_document.id}")
    assert detach_res.status_code == 404


def test_delete_conversation_preserves_reusable_documents(client, test_db, sample_document):
    """Deleting a conversation removes junction rows but preserves DocumentModel."""
    doc_id = sample_document.id
    create_res = client.post("/api/conversations", json={"title": "Ephemeral Session"})
    conv_id = create_res.json()["id"]

    client.post(
        f"/api/conversations/{conv_id}/documents",
        json={"document_id": doc_id},
    )

    # Delete conversation
    del_res = client.delete(f"/api/conversations/{conv_id}")
    assert del_res.status_code == 204

    # Underlying document still exists in SQLite library
    persisted_doc = test_db.get(DocumentModel, doc_id)
    assert persisted_doc is not None
    assert persisted_doc.filename == "os_principles.pdf"


def test_detach_document_preserves_underlying_document(client, test_db, sample_document):
    """Detaching a document removes junction row but preserves DocumentModel."""
    doc_id = sample_document.id
    create_res = client.post("/api/conversations", json={"title": "Keep Document Session"})
    conv_id = create_res.json()["id"]

    client.post(
        f"/api/conversations/{conv_id}/documents",
        json={"document_id": doc_id},
    )

    detach_res = client.delete(f"/api/conversations/{conv_id}/documents/{doc_id}")
    assert detach_res.status_code == 204

    persisted_doc = test_db.get(DocumentModel, doc_id)
    assert persisted_doc is not None
    assert persisted_doc.id == doc_id


# ===========================================================================
# 3. Message History & Citations Tests
# ===========================================================================

def test_get_conversation_messages_empty(client):
    """GET /api/conversations/{id}/messages returns empty envelope for new conversation."""
    create_res = client.post("/api/conversations")
    conv_id = create_res.json()["id"]

    msg_res = client.get(f"/api/conversations/{conv_id}/messages")
    assert msg_res.status_code == 200
    data = msg_res.json()
    assert data["messages"] == []
    assert data["total"] == 0
    assert data["skip"] == 0
    assert data["limit"] == 50


def test_get_conversation_messages_chronological_with_citations(
    client, test_db: Session, sample_document
):
    """GET /api/conversations/{id}/messages returns turns in order with nested citations."""
    conv = ConversationModel(id=uuid.uuid4().hex, title="RAG Thread")
    test_db.add(conv)
    test_db.commit()

    # Link document
    assoc = ConversationDocumentModel(conversation_id=conv.id, document_id=sample_document.id)
    test_db.add(assoc)

    # User message
    user_msg = MessageModel(
        id=uuid.uuid4().hex,
        conversation_id=conv.id,
        role="user",
        content="What is virtual memory?",
        insufficient_evidence=False,
        retrieved_chunks_count=0,
        created_at=datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc),
    )
    test_db.add(user_msg)
    test_db.commit()

    # Assistant message
    asst_msg = MessageModel(
        id=uuid.uuid4().hex,
        conversation_id=conv.id,
        role="assistant",
        content="Virtual memory provides memory isolation.",
        insufficient_evidence=False,
        retrieved_chunks_count=1,
        created_at=datetime(2026, 11, 7, 10, 0, 5, tzinfo=timezone.utc),
    )
    test_db.add(asst_msg)
    test_db.commit()

    # Citation
    citation = CitationModel(
        id=uuid.uuid4().hex,
        message_id=asst_msg.id,
        document_id=sample_document.id,
        source_id="S1",
        document_name=sample_document.filename,
        page_number=12,
        chunk_id=f"{sample_document.id}_chunk_0",
        excerpt="Virtual memory isolates address spaces.",
    )
    test_db.add(citation)
    test_db.commit()

    response = client.get(f"/api/conversations/{conv.id}/messages")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 2
    assert len(data["messages"]) == 2

    # Check chronological ordering: user first, assistant second
    assert data["messages"][0]["role"] == "user"
    assert data["messages"][0]["content"] == "What is virtual memory?"
    assert data["messages"][0]["citations"] == []

    assert data["messages"][1]["role"] == "assistant"
    assert data["messages"][1]["content"] == "Virtual memory provides memory isolation."
    assert len(data["messages"][1]["citations"]) == 1
    cit = data["messages"][1]["citations"][0]
    assert cit["source_id"] == "S1"
    assert cit["document_id"] == sample_document.id
    assert cit["page_number"] == 12
    assert cit["chunk_id"] == f"{sample_document.id}_chunk_0"


def test_get_conversation_messages_cross_talk_isolation(client, test_db: Session):
    """GET /api/conversations/{id}/messages does not leak messages from other conversations."""
    conv_a = ConversationModel(id=uuid.uuid4().hex, title="Conv A")
    conv_b = ConversationModel(id=uuid.uuid4().hex, title="Conv B")
    test_db.add_all([conv_a, conv_b])
    test_db.commit()

    msg_a = MessageModel(
        id=uuid.uuid4().hex, conversation_id=conv_a.id, role="user", content="Message in A"
    )
    msg_b = MessageModel(
        id=uuid.uuid4().hex, conversation_id=conv_b.id, role="user", content="Message in B"
    )
    test_db.add_all([msg_a, msg_b])
    test_db.commit()

    res_a = client.get(f"/api/conversations/{conv_a.id}/messages")
    assert res_a.status_code == 200
    assert res_a.json()["total"] == 1
    assert res_a.json()["messages"][0]["content"] == "Message in A"

    res_b = client.get(f"/api/conversations/{conv_b.id}/messages")
    assert res_b.status_code == 200
    assert res_b.json()["total"] == 1
    assert res_b.json()["messages"][0]["content"] == "Message in B"


def test_get_conversation_messages_pagination(client, test_db: Session):
    """GET /api/conversations/{id}/messages pagination works with skip and limit."""
    conv = ConversationModel(id=uuid.uuid4().hex, title="Paged Messages")
    test_db.add(conv)
    test_db.commit()

    for i in range(5):
        msg = MessageModel(
            id=uuid.uuid4().hex,
            conversation_id=conv.id,
            role="user",
            content=f"Message {i}",
        )
        test_db.add(msg)
    test_db.commit()

    paged = client.get(f"/api/conversations/{conv.id}/messages?skip=1&limit=2")
    assert paged.status_code == 200
    data = paged.json()
    assert data["total"] == 5
    assert len(data["messages"]) == 2
    assert data["skip"] == 1
    assert data["limit"] == 2


def test_get_conversation_messages_not_found(client):
    """GET /api/conversations/{bad_id}/messages returns 404."""
    response = client.get("/api/conversations/nonexistent_conv/messages")
    assert response.status_code == 404


# ===========================================================================
# 4. Error Handling and Database Sanitization Tests
# ===========================================================================

def test_internal_database_error_is_sanitized(client, monkeypatch):
    """500 responses return sanitized messages without leaking database credentials or SQL."""
    from sqlalchemy.exc import OperationalError
    from app.services.conversation_service import ConversationService

    def mock_db_error(*args, **kwargs):
        raise OperationalError(
            statement="SELECT * FROM conversations WHERE secret_token = 'xyz'",
            params={},
            orig=Exception("connection to postgresql://postgres:secret_pass@localhost:5432 failed"),
        )

    monkeypatch.setattr(ConversationService, "get_conversations", mock_db_error)

    response = client.get("/api/conversations")
    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "database error occurred" in detail.lower()
    # Confirm no sensitive details, SQL statements, or passwords leaked
    assert "secret_pass" not in detail
    assert "secret_token" not in detail
    assert "SELECT *" not in detail


