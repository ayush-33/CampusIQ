"""Phase 2.1 tests for Gemini OCR configuration, DocumentModel OCR fields, and Alembic migration."""

from datetime import datetime, timezone
from pathlib import Path
import uuid

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
import pytest
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings, settings
from app.db.database import Base
import app.models  # noqa: F401 - Ensure all ORM models are registered
from app.models.document import DocumentModel

BACKEND_DIR = Path(__file__).resolve().parent.parent

OCR_ENV_KEYS = (
    "GEMINI_OCR_ENABLED",
    "GEMINI_OCR_MODEL_NAME",
    "GEMINI_OCR_DPI",
    "GEMINI_OCR_TIMEOUT_SECONDS",
    "GEMINI_OCR_TOTAL_TIMEOUT_SECONDS",
    "GEMINI_OCR_MAX_RETRIES",
    "GEMINI_OCR_MAX_OUTPUT_TOKENS",
    "OCR_MIN_DIGITAL_TEXT_CHARS",
)


def _clear_ocr_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove all OCR environment variables before instantiating Settings."""
    for key in OCR_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# 1. OCR Configuration Tests
# ---------------------------------------------------------------------------


def test_ocr_configuration_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify OCR is disabled by default and exposes expected independent defaults."""
    _clear_ocr_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-shared-key")

    cfg = Settings()

    assert cfg.GEMINI_OCR_ENABLED is False
    assert cfg.GEMINI_OCR_MODEL_NAME == "gemini-3.5-flash-lite"
    assert cfg.GEMINI_OCR_DPI == 200
    assert cfg.GEMINI_OCR_TIMEOUT_SECONDS == 45.0
    assert cfg.GEMINI_OCR_TOTAL_TIMEOUT_SECONDS == 120.0
    assert cfg.GEMINI_OCR_MAX_RETRIES == 3
    assert cfg.GEMINI_OCR_MAX_OUTPUT_TOKENS == 4096
    assert cfg.OCR_MIN_DIGITAL_TEXT_CHARS == 50
    assert cfg.GEMINI_API_KEY == "test-shared-key"


@pytest.mark.parametrize("truthy", ["1", "true", "TRUE", "yes", "on"])
def test_ocr_configuration_env_overrides_truthy(
    monkeypatch: pytest.MonkeyPatch, truthy: str
) -> None:
    """Verify truthy GEMINI_OCR_ENABLED values and explicit overrides take effect."""
    _clear_ocr_env(monkeypatch)
    monkeypatch.setenv("GEMINI_OCR_ENABLED", truthy)
    monkeypatch.setenv("GEMINI_OCR_MODEL_NAME", "gemini-2.5-pro")
    monkeypatch.setenv("GEMINI_OCR_DPI", "300")
    monkeypatch.setenv("GEMINI_OCR_TIMEOUT_SECONDS", "60.5")
    monkeypatch.setenv("GEMINI_OCR_TOTAL_TIMEOUT_SECONDS", "240.0")
    monkeypatch.setenv("GEMINI_OCR_MAX_RETRIES", "2")
    monkeypatch.setenv("GEMINI_OCR_MAX_OUTPUT_TOKENS", "2048")
    monkeypatch.setenv("OCR_MIN_DIGITAL_TEXT_CHARS", "120")

    cfg = Settings()

    assert cfg.GEMINI_OCR_ENABLED is True
    assert cfg.GEMINI_OCR_MODEL_NAME == "gemini-2.5-pro"
    assert cfg.GEMINI_OCR_DPI == 300
    assert cfg.GEMINI_OCR_TIMEOUT_SECONDS == 60.5
    assert cfg.GEMINI_OCR_TOTAL_TIMEOUT_SECONDS == 240.0
    assert cfg.GEMINI_OCR_MAX_RETRIES == 2
    assert cfg.GEMINI_OCR_MAX_OUTPUT_TOKENS == 2048
    assert cfg.OCR_MIN_DIGITAL_TEXT_CHARS == 120


@pytest.mark.parametrize("falsy", ["0", "false", "no", "off", "random", ""])
def test_ocr_enabled_falsy_values(monkeypatch: pytest.MonkeyPatch, falsy: str) -> None:
    """Verify non-truthy values keep OCR safely disabled."""
    _clear_ocr_env(monkeypatch)
    monkeypatch.setenv("GEMINI_OCR_ENABLED", falsy)
    cfg = Settings()
    assert cfg.GEMINI_OCR_ENABLED is False


def test_ocr_configuration_validation_and_clamping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify boundary clamping and fallback behavior for invalid/out-of-range OCR settings."""
    _clear_ocr_env(monkeypatch)

    # Lower-bound clamping and blank model fallback
    monkeypatch.setenv("GEMINI_OCR_MODEL_NAME", "   ")
    monkeypatch.setenv("GEMINI_OCR_DPI", "10")
    monkeypatch.setenv("GEMINI_OCR_TIMEOUT_SECONDS", "1.0")
    monkeypatch.setenv("GEMINI_OCR_TOTAL_TIMEOUT_SECONDS", "0.5")
    monkeypatch.setenv("GEMINI_OCR_MAX_RETRIES", "-3")
    monkeypatch.setenv("GEMINI_OCR_MAX_OUTPUT_TOKENS", "32")
    monkeypatch.setenv("OCR_MIN_DIGITAL_TEXT_CHARS", "-10")

    low_cfg = Settings()
    assert low_cfg.GEMINI_OCR_MODEL_NAME == "gemini-3.5-flash-lite"
    assert low_cfg.GEMINI_OCR_DPI == 72
    assert low_cfg.GEMINI_OCR_TIMEOUT_SECONDS == 5.0
    assert low_cfg.GEMINI_OCR_TOTAL_TIMEOUT_SECONDS == 5.0
    assert low_cfg.GEMINI_OCR_MAX_RETRIES == 0
    assert low_cfg.GEMINI_OCR_MAX_OUTPUT_TOKENS == 256
    assert low_cfg.OCR_MIN_DIGITAL_TEXT_CHARS == 0

    # Upper-bound clamping
    monkeypatch.setenv("GEMINI_OCR_DPI", "1200")
    monkeypatch.setenv("GEMINI_OCR_TIMEOUT_SECONDS", "999.0")
    monkeypatch.setenv("GEMINI_OCR_TOTAL_TIMEOUT_SECONDS", "9999.0")
    monkeypatch.setenv("GEMINI_OCR_MAX_RETRIES", "99")
    monkeypatch.setenv("GEMINI_OCR_MAX_OUTPUT_TOKENS", "65536")
    monkeypatch.setenv("OCR_MIN_DIGITAL_TEXT_CHARS", "50000")

    high_cfg = Settings()
    assert high_cfg.GEMINI_OCR_DPI == 600
    assert high_cfg.GEMINI_OCR_TIMEOUT_SECONDS == 180.0
    assert high_cfg.GEMINI_OCR_TOTAL_TIMEOUT_SECONDS == 600.0
    assert high_cfg.GEMINI_OCR_MAX_RETRIES == 5
    assert high_cfg.GEMINI_OCR_MAX_OUTPUT_TOKENS == 8192
    assert high_cfg.OCR_MIN_DIGITAL_TEXT_CHARS == 2000

    # Non-numeric invalid strings revert to defaults
    monkeypatch.setenv("GEMINI_OCR_DPI", "invalid")
    monkeypatch.setenv("GEMINI_OCR_TIMEOUT_SECONDS", "nan_text")
    monkeypatch.setenv("GEMINI_OCR_TOTAL_TIMEOUT_SECONDS", "bad")
    monkeypatch.setenv("GEMINI_OCR_MAX_RETRIES", "nope")
    monkeypatch.setenv("GEMINI_OCR_MAX_OUTPUT_TOKENS", "abc")
    monkeypatch.setenv("OCR_MIN_DIGITAL_TEXT_CHARS", "xyz")

    fallback_cfg = Settings()
    assert fallback_cfg.GEMINI_OCR_DPI == 200
    assert fallback_cfg.GEMINI_OCR_TIMEOUT_SECONDS == 45.0
    assert fallback_cfg.GEMINI_OCR_TOTAL_TIMEOUT_SECONDS == 120.0
    assert fallback_cfg.GEMINI_OCR_MAX_RETRIES == 3
    assert fallback_cfg.GEMINI_OCR_MAX_OUTPUT_TOKENS == 4096
    assert fallback_cfg.OCR_MIN_DIGITAL_TEXT_CHARS == 50


def test_ocr_configuration_independent_from_answer_generation_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify changing OCR settings does not mutate answer-generation Gemini reliability config."""
    _clear_ocr_env(monkeypatch)
    monkeypatch.setenv("GEMINI_MODEL_NAME", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "30.0")
    monkeypatch.setenv("GEMINI_TOTAL_TIMEOUT_SECONDS", "45.0")
    monkeypatch.setenv("GEMINI_MAX_RETRIES", "3")
    monkeypatch.setenv("GEMINI_MAX_OUTPUT_TOKENS", "1024")
    monkeypatch.setenv("GEMINI_FALLBACK_ENABLED", "false")

    monkeypatch.setenv("GEMINI_OCR_ENABLED", "true")
    monkeypatch.setenv("GEMINI_OCR_MODEL_NAME", "gemini-2.5-flash")
    monkeypatch.setenv("GEMINI_OCR_TIMEOUT_SECONDS", "90.0")
    monkeypatch.setenv("GEMINI_OCR_TOTAL_TIMEOUT_SECONDS", "300.0")
    monkeypatch.setenv("GEMINI_OCR_MAX_RETRIES", "1")
    monkeypatch.setenv("GEMINI_OCR_MAX_OUTPUT_TOKENS", "6000")

    cfg = Settings()

    assert cfg.GEMINI_MODEL_NAME == "gemini-3.5-flash-lite"
    assert cfg.GEMINI_TIMEOUT_SECONDS == 30.0
    assert cfg.GEMINI_TOTAL_TIMEOUT_SECONDS == 45.0
    assert cfg.GEMINI_MAX_RETRIES == 3
    assert cfg.GEMINI_MAX_OUTPUT_TOKENS == 1024
    assert cfg.GEMINI_FALLBACK_ENABLED is False

    assert cfg.GEMINI_OCR_ENABLED is True
    assert cfg.GEMINI_OCR_MODEL_NAME == "gemini-2.5-flash"
    assert cfg.GEMINI_OCR_TIMEOUT_SECONDS == 90.0
    assert cfg.GEMINI_OCR_TOTAL_TIMEOUT_SECONDS == 300.0
    assert cfg.GEMINI_OCR_MAX_RETRIES == 1
    assert cfg.GEMINI_OCR_MAX_OUTPUT_TOKENS == 6000


# ---------------------------------------------------------------------------
# 2. DocumentModel OCR Fields & Compatibility Tests
# ---------------------------------------------------------------------------


def test_document_model_ocr_columns_and_defaults() -> None:
    """Verify OCR metadata columns, defaults, nullability, and persistence on DocumentModel."""
    table = Base.metadata.tables["documents"]
    for col_name in (
        "ocr_status",
        "extraction_method",
        "ocr_retry_count",
        "ocr_error_message",
        "page_extraction_metadata",
        "processed_at",
    ):
        assert col_name in table.columns

    assert table.columns["ocr_status"].nullable is False
    assert table.columns["extraction_method"].nullable is True
    assert table.columns["ocr_retry_count"].nullable is False
    assert table.columns["ocr_error_message"].nullable is True
    assert table.columns["page_extraction_metadata"].nullable is False
    assert table.columns["processed_at"].nullable is True

    test_engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(test_engine)
    try:
        with Session(test_engine) as session:
            doc1_id = uuid.uuid4().hex
            doc2_id = uuid.uuid4().hex

            # Legacy-style construction without any OCR kwargs
            doc1 = DocumentModel(
                id=doc1_id,
                filename="digital_notes.pdf",
                stored_filename=f"{doc1_id}.pdf",
                file_path=f"uploads/{doc1_id}.pdf",
                file_size=12345,
            )
            doc2 = DocumentModel(
                id=doc2_id,
                filename="scanned_notes.pdf",
                stored_filename=f"{doc2_id}.pdf",
                file_path=f"uploads/{doc2_id}.pdf",
                file_size=67890,
            )
            session.add_all([doc1, doc2])
            session.commit()

            loaded1 = session.get(DocumentModel, doc1_id)
            loaded2 = session.get(DocumentModel, doc2_id)
            assert loaded1 is not None and loaded2 is not None

            assert loaded1.ocr_status == "pending"
            assert loaded1.extraction_method is None
            assert loaded1.ocr_retry_count == 0
            assert loaded1.ocr_error_message is None
            assert loaded1.page_extraction_metadata == {}
            assert loaded1.processed_at is None

            # Ensure page_extraction_metadata default dict is never shared across rows
            assert loaded1.page_extraction_metadata is not loaded2.page_extraction_metadata
    finally:
        Base.metadata.drop_all(test_engine)
        test_engine.dispose()


def test_document_model_nullable_and_populated_ocr_fields() -> None:
    """Verify OCR metadata fields accept valid populated states and enforce non-negative retry count."""
    test_engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(test_engine)
    try:
        processed_ts = datetime(2026, 12, 4, 15, 30, 0, tzinfo=timezone.utc)
        metadata_payload = {
            "total_pages": 2,
            "pages": {
                "1": {"method": "pymupdf", "chars": 840},
                "2": {"method": "gemini_ocr", "chars": 412},
            },
        }
        doc_id = uuid.uuid4().hex

        with Session(test_engine) as session:
            doc = DocumentModel(
                id=doc_id,
                filename="hybrid_notes.pdf",
                stored_filename=f"{doc_id}.pdf",
                file_path=f"uploads/{doc_id}.pdf",
                file_size=54321,
                processing_status="completed",
                indexing_status="completed",
                total_pages=2,
                total_chunks=4,
                ocr_status="completed",
                extraction_method="hybrid",
                ocr_retry_count=1,
                ocr_error_message="Page 2 retried once due to transient 503",
                page_extraction_metadata=metadata_payload,
                processed_at=processed_ts,
            )
            session.add(doc)
            session.commit()

            loaded = session.scalar(
                select(DocumentModel).where(DocumentModel.id == doc_id)
            )
            assert loaded is not None
            assert loaded.ocr_status == "completed"
            assert loaded.extraction_method == "hybrid"
            assert loaded.ocr_retry_count == 1
            assert loaded.ocr_error_message == "Page 2 retried once due to transient 503"
            assert loaded.page_extraction_metadata == metadata_payload
            assert loaded.processed_at is not None

            # Clear nullable fields back to None
            loaded.extraction_method = None
            loaded.ocr_error_message = None
            loaded.processed_at = None
            session.commit()
            session.refresh(loaded)
            assert loaded.extraction_method is None
            assert loaded.ocr_error_message is None
            assert loaded.processed_at is None

            # Negative ocr_retry_count violates check constraint
            bad_id = uuid.uuid4().hex
            session.add(
                DocumentModel(
                    id=bad_id,
                    filename="bad.pdf",
                    stored_filename=f"{bad_id}.pdf",
                    file_path=f"uploads/{bad_id}.pdf",
                    file_size=100,
                    ocr_retry_count=-1,
                )
            )
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()
    finally:
        Base.metadata.drop_all(test_engine)
        test_engine.dispose()


# ---------------------------------------------------------------------------
# 3. Alembic Migration Upgrade / Downgrade Tests (Isolated Temp SQLite DB)
# ---------------------------------------------------------------------------


def test_alembic_ocr_migration_upgrade_and_downgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify migration 8347a85e1cff upgrades pre-existing rows safely and downgrades cleanly."""
    alembic_cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    script = ScriptDirectory.from_config(alembic_cfg)

    heads = script.get_heads()
    assert heads == ["8347a85e1cff"]
    rev = script.get_revision("8347a85e1cff")
    assert rev is not None
    assert rev.down_revision == "10924bff2ec1"

    db_file = tmp_path / "migration_test.db"
    sqlite_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setattr(settings, "DATABASE_URL", sqlite_url)
    alembic_cfg.set_main_option("sqlalchemy.url", sqlite_url)

    # 1. Upgrade to parent revision 10924bff2ec1 and insert an existing document row
    command.upgrade(alembic_cfg, "10924bff2ec1")
    engine = create_engine(sqlite_url)
    try:
        legacy_id = uuid.uuid4().hex
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO documents "
                    "(id, title, filename, stored_filename, file_path, file_size, content_type, "
                    "processing_status, indexing_status, total_pages, total_chunks, sha256_hash, "
                    "created_at, updated_at) "
                    "VALUES "
                    "(:id, 'Legacy PDF', 'legacy.pdf', :stored, :fpath, 4096, 'application/pdf', "
                    "'completed', 'completed', 5, 12, 'abc123', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
                ),
                {"id": legacy_id, "stored": f"{legacy_id}.pdf", "fpath": f"uploads/{legacy_id}.pdf"},
            )

        # 2. Upgrade to new OCR head 8347a85e1cff and verify columns + backfilled server defaults
        command.upgrade(alembic_cfg, "head")
        insp = inspect(engine)
        cols = {c["name"] for c in insp.get_columns("documents")}
        assert {
            "ocr_status",
            "extraction_method",
            "ocr_retry_count",
            "ocr_error_message",
            "page_extraction_metadata",
            "processed_at",
        }.issubset(cols)

        indexes = {idx["name"] for idx in insp.get_indexes("documents")}
        assert "ix_documents_ocr_status" in indexes
        assert "ix_documents_extraction_method" in indexes

        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT ocr_status, extraction_method, ocr_retry_count, "
                    "ocr_error_message, page_extraction_metadata, processed_at "
                    "FROM documents WHERE id = :id"
                ),
                {"id": legacy_id},
            ).mappings().one()
            assert row["ocr_status"] == "pending"
            assert row["extraction_method"] is None
            assert row["ocr_retry_count"] == 0
            assert row["ocr_error_message"] is None
            assert row["page_extraction_metadata"] in ({}, "{}")
            assert row["processed_at"] is None

        # 3. Downgrade back to 10924bff2ec1 and verify OCR columns/indexes removed cleanly
        command.downgrade(alembic_cfg, "10924bff2ec1")
        insp_after_down = inspect(engine)
        cols_after_down = {c["name"] for c in insp_after_down.get_columns("documents")}
        for removed_col in (
            "ocr_status",
            "extraction_method",
            "ocr_retry_count",
            "ocr_error_message",
            "page_extraction_metadata",
            "processed_at",
        ):
            assert removed_col not in cols_after_down

        # Pre-existing legacy row remains intact after downgrade
        with engine.connect() as conn:
            preserved = conn.execute(
                text("SELECT filename, total_pages FROM documents WHERE id = :id"),
                {"id": legacy_id},
            ).one()
            assert preserved == ("legacy.pdf", 5)

        # 4. Re-upgrade cleanly to head
        command.upgrade(alembic_cfg, "head")
    finally:
        engine.dispose()
