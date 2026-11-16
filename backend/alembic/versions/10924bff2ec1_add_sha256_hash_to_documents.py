"""add_sha256_hash_to_documents

Revision ID: 10924bff2ec1
Revises: 756d7a9e0018
Create Date: 2026-11-14 12:04:23.475267

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '10924bff2ec1'
down_revision: Union[str, Sequence[str], None] = '756d7a9e0018'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema to add sha256_hash and partial unique index."""
    # 1. Add sha256_hash column to documents table
    op.add_column('documents', sa.Column('sha256_hash', sa.String(length=64), nullable=True))

    # 2. Add regular index for fast sha256_hash lookup
    op.create_index(op.f('ix_documents_sha256_hash'), 'documents', ['sha256_hash'], unique=False)

    # 3. Add partial unique index ensuring no two completed documents have duplicate content
    op.create_index(
        'uq_documents_completed_sha256',
        'documents',
        ['sha256_hash'],
        unique=True,
        postgresql_where=sa.text("indexing_status = 'completed'"),
    )

    # 4. Backfill SHA-256 hashes for the 2 verified genuine academic documents
    op.execute(
        sa.text(
            "UPDATE documents SET sha256_hash = 'd737e34aab58103c2805160c2db34154582045fcbf0e90d3be89f46855b8d4a5' "
            "WHERE id = 'da0ab2bb01b34c61959ff4b61fadfbe1';"
        )
    )
    op.execute(
        sa.text(
            "UPDATE documents SET sha256_hash = 'e6c7e25402113564586ebd96e12ce158aa1a1ebe09f9ab01f55d2b41ea2b9263' "
            "WHERE id = '836873ef50044ca6ac695e64260c9959';"
        )
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        'uq_documents_completed_sha256',
        table_name='documents',
        postgresql_where=sa.text("indexing_status = 'completed'"),
    )
    op.drop_index(op.f('ix_documents_sha256_hash'), table_name='documents')
    op.drop_column('documents', 'sha256_hash')
