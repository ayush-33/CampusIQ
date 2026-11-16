"""Automated tests for VidyaAI SQLAlchemy ORM models and relationships."""

import uuid
from datetime import datetime, timezone
import pytest
from sqlalchemy import create_engine, inspect, select
from sqlalchemy.orm import Session
from app.db.database import Base
from app.models import (
    CitationModel,
    ConversationDocumentModel,
    ConversationModel,
    DocumentModel,
    MessageModel,
    TaskJobModel,
)


def test_models_importable_and_use_shared_base():
    """Verify all model classes inherit from the shared Base DeclarativeBase."""
    for model_cls in [
        DocumentModel,
        ConversationModel,
        MessageModel,
        ConversationDocumentModel,
        CitationModel,
        TaskJobModel,
    ]:
        assert issubclass(model_cls, Base)
        assert model_cls.__tablename__ in Base.metadata.tables


def test_table_names():
    """Verify table names match the specified architecture."""
    assert DocumentModel.__tablename__ == "documents"
    assert ConversationModel.__tablename__ == "conversations"
    assert MessageModel.__tablename__ == "messages"
    assert ConversationDocumentModel.__tablename__ == "conversation_documents"
    assert CitationModel.__tablename__ == "message_citations"
    assert TaskJobModel.__tablename__ == "jobs"


def test_document_model_columns_and_id_compatibility():
    """Verify DocumentModel columns and compatibility with existing 32-hex IDs."""
    table = Base.metadata.tables["documents"]
    column_names = {c.name for c in table.columns}
    expected = {
        "id",
        "title",
        "filename",
        "stored_filename",
        "file_path",
        "file_size",
        "content_type",
        "processing_status",
        "indexing_status",
        "total_pages",
        "total_chunks",
        "created_at",
        "updated_at",
    }
    assert expected.issubset(column_names)

    # Check primary key
    assert [c.name for c in table.primary_key.columns] == ["id"]

    # Verify non-null constraints
    assert not table.columns["filename"].nullable
    assert not table.columns["stored_filename"].nullable
    assert not table.columns["file_path"].nullable
    assert not table.columns["file_size"].nullable

    # Verify compatibility with real existing document ID from data/documents.json
    real_doc_id = "da0ab2bb01b34c61959ff4b61fadfbe1"
    doc = DocumentModel(
        id=real_doc_id,
        filename="ZTH - Case Study (1).pdf",
        stored_filename=f"{real_doc_id}.pdf",
        file_path=f"uploads/{real_doc_id}.pdf",
        file_size=87783,
    )
    assert doc.id == real_doc_id
    assert doc.filename == "ZTH - Case Study (1).pdf"


def test_conversation_model_columns_and_defaults():
    """Verify ConversationModel columns and default values."""
    table = Base.metadata.tables["conversations"]
    column_names = {c.name for c in table.columns}
    assert {"id", "title", "created_at", "updated_at"}.issubset(column_names)
    assert [c.name for c in table.primary_key.columns] == ["id"]

    conv = ConversationModel(title="CS101 Revision")
    assert conv.title == "CS101 Revision"


def test_message_model_columns_and_foreign_keys():
    """Verify MessageModel columns, foreign key to conversations, and constraints."""
    table = Base.metadata.tables["messages"]
    column_names = {c.name for c in table.columns}
    assert {
        "id",
        "conversation_id",
        "role",
        "content",
        "insufficient_evidence",
        "retrieved_chunks_count",
        "created_at",
    }.issubset(column_names)

    # Check foreign key
    fks = list(table.foreign_keys)
    assert any(
        fk.target_fullname == "conversations.id" and fk.ondelete == "CASCADE"
        for fk in fks
    )


def test_conversation_document_composite_primary_key():
    """Verify ConversationDocumentModel uses composite PK and foreign keys."""
    table = Base.metadata.tables["conversation_documents"]
    pk_cols = {c.name for c in table.primary_key.columns}
    assert pk_cols == {"conversation_id", "document_id"}

    fks = {fk.target_fullname for fk in table.foreign_keys}
    assert "conversations.id" in fks
    assert "documents.id" in fks


def test_citation_model_columns_and_foreign_keys():
    """Verify CitationModel provenance columns and foreign keys."""
    table = Base.metadata.tables["message_citations"]
    column_names = {c.name for c in table.columns}
    assert {
        "id",
        "message_id",
        "document_id",
        "source_id",
        "document_name",
        "page_number",
        "chunk_id",
        "excerpt",
        "created_at",
    }.issubset(column_names)

    fks = {fk.target_fullname for fk in table.foreign_keys}
    assert "messages.id" in fks
    assert "documents.id" in fks


def test_job_model_columns_and_foreign_keys():
    """Verify TaskJobModel execution tracking columns."""
    table = Base.metadata.tables["jobs"]
    column_names = {c.name for c in table.columns}
    assert {
        "id",
        "document_id",
        "job_type",
        "status",
        "progress",
        "error_message",
        "created_at",
        "started_at",
        "completed_at",
    }.issubset(column_names)

    fks = {fk.target_fullname for fk in table.foreign_keys}
    assert "documents.id" in fks


def test_in_memory_sqlite_schema_creation_and_lifecycle():
    """Verify DDL creation, entity relationships, reusability, and safe cascading in isolated SQLite."""
    test_engine = create_engine("sqlite:///:memory:")
    # Create all tables on the temporary in-memory engine only
    Base.metadata.create_all(test_engine)

    try:
        with Session(test_engine) as session:
            # 1. Create a reusable document with existing hex ID format
            doc_id = uuid.uuid4().hex
            doc = DocumentModel(
                id=doc_id,
                title="Introduction to Machine Learning",
                filename="ml_intro.pdf",
                stored_filename=f"{doc_id}.pdf",
                file_path=f"uploads/{doc_id}.pdf",
                file_size=204800,
                processing_status="completed",
                indexing_status="completed",
                total_pages=10,
                total_chunks=35,
            )
            session.add(doc)
            session.commit()

            # 2. Create conversation session
            conv = ConversationModel(title="Exam Prep Week 1")
            session.add(conv)
            session.commit()

            # 3. Associate document with conversation
            assoc = ConversationDocumentModel(
                conversation_id=conv.id,
                document_id=doc.id,
            )
            session.add(assoc)
            session.commit()

            # 4. Add user question message
            user_msg = MessageModel(
                conversation_id=conv.id,
                role="user",
                content="What is gradient descent?",
            )
            session.add(user_msg)
            session.commit()

            # 5. Add assistant answer message with citation
            asst_msg = MessageModel(
                conversation_id=conv.id,
                role="assistant",
                content="Gradient descent is an optimization algorithm...",
                insufficient_evidence=False,
                retrieved_chunks_count=3,
            )
            session.add(asst_msg)
            session.commit()

            citation = CitationModel(
                message_id=asst_msg.id,
                document_id=doc.id,
                source_id="S1",
                document_name="ml_intro.pdf",
                page_number=3,
                chunk_id=f"{doc_id}_p3_c2",
                excerpt="Gradient descent updates weights iteratively in the direction of steepest descent.",
            )
            session.add(citation)

            # 6. Add background job
            job = TaskJobModel(
                document_id=doc.id,
                job_type="indexing",
                status="completed",
                progress=100.0,
            )
            session.add(job)
            session.commit()

            # 7. Verify relationship navigation
            reloaded_conv = session.scalar(
                select(ConversationModel).where(ConversationModel.id == conv.id)
            )
            assert reloaded_conv is not None
            assert len(reloaded_conv.messages) == 2
            assert reloaded_conv.messages[1].citations[0].chunk_id == f"{doc_id}_p3_c2"
            assert len(reloaded_conv.document_associations) == 1
            assert reloaded_conv.document_associations[0].document_id == doc_id

            # 8. Test Safe Conversation Deletion:
            # Deleting conversation must delete its messages and associations,
            # BUT the reusable document must remain intact in the library!
            session.delete(reloaded_conv)
            session.commit()

            # Verify conversation and messages are gone
            assert session.scalar(select(ConversationModel).where(ConversationModel.id == conv.id)) is None
            assert session.scalars(select(MessageModel).where(MessageModel.conversation_id == conv.id)).all() == []
            assert session.scalars(select(ConversationDocumentModel).where(ConversationDocumentModel.conversation_id == conv.id)).all() == []

            # Verify document still exists safely in the library!
            persisted_doc = session.scalar(select(DocumentModel).where(DocumentModel.id == doc_id))
            assert persisted_doc is not None
            assert persisted_doc.title == "Introduction to Machine Learning"

            # 9. Verify document reusability with a second conversation
            conv2 = ConversationModel(title="Study Session 2")
            session.add(conv2)
            session.commit()

            assoc2 = ConversationDocumentModel(
                conversation_id=conv2.id,
                document_id=persisted_doc.id,
            )
            session.add(assoc2)
            session.commit()
            assert len(persisted_doc.conversation_associations) == 1
    finally:
        Base.metadata.drop_all(test_engine)
        test_engine.dispose()

