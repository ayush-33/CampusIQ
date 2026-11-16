"""Automated tests for Alembic migration configuration and generated revision scripts."""

from pathlib import Path
from alembic.config import Config
from alembic.script import ScriptDirectory
from app.core.config import settings
from app.db.database import Base
import app.models  # noqa: F401 - Register all models

BACKEND_DIR = Path(__file__).resolve().parent.parent


def test_alembic_ini_and_directory_structure():
    """Verify alembic.ini and migration folders exist and are properly located."""
    ini_path = BACKEND_DIR / "alembic.ini"
    env_path = BACKEND_DIR / "alembic" / "env.py"
    versions_dir = BACKEND_DIR / "alembic" / "versions"

    assert ini_path.is_file()
    assert env_path.is_file()
    assert versions_dir.is_dir()


def test_alembic_ini_contains_no_exposed_credentials():
    """Verify alembic.ini does not expose sensitive database passwords or credentials."""
    ini_path = BACKEND_DIR / "alembic.ini"
    content = ini_path.read_text(encoding="utf-8")
    assert "vidyaai" not in content
    # Ensure raw secret is not present in alembic.ini
    if settings.DATABASE_URL:
        # If there is a password in DATABASE_URL, ensure it doesn't appear in alembic.ini
        from sqlalchemy.engine import make_url
        parsed = make_url(settings.DATABASE_URL)
        if parsed.password:
            assert parsed.password not in content


def test_alembic_metadata_discovers_all_models():
    """Verify target_metadata contains all 6 application tables."""
    table_names = set(Base.metadata.tables.keys())
    expected_tables = {
        "documents",
        "conversations",
        "messages",
        "conversation_documents",
        "message_citations",
        "jobs",
    }
    assert expected_tables.issubset(table_names)


def test_initial_migration_script_generated():
    """Verify the initial migration script exists and has valid revision structure."""
    alembic_cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    script = ScriptDirectory.from_config(alembic_cfg)

    # Check heads
    heads = script.get_heads()
    assert len(heads) == 1

    # Verify initial migration has no parent and creates initial schema
    base_rev = script.get_base()
    assert base_rev is not None
    revision = script.get_revision(base_rev)
    assert revision is not None
    assert revision.down_revision is None  # Initial migration has no parent
    assert revision.doc == "create_initial_schema"

    # Verify script content defines upgrade and downgrade
    migration_path = Path(revision.path)
    assert migration_path.is_file()
    content = migration_path.read_text(encoding="utf-8")
    assert "def upgrade() -> None:" in content
    assert "def downgrade() -> None:" in content
    assert "op.create_table('documents'" in content
    assert "op.create_table('conversations'" in content
    assert "op.create_table('messages'" in content
    assert "op.create_table('conversation_documents'" in content
    assert "op.create_table('message_citations'" in content
    assert "op.create_table('jobs'" in content

