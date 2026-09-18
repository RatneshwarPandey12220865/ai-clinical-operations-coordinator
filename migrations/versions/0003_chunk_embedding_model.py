"""Record which embedding model produced each vector-store chunk.

Existing rows were produced by the 512-d hashing embedder.

Revision ID: 0003
Revises: 0002
Create Date: 2026-09-19
"""
import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("document_chunks") as batch:
        batch.add_column(sa.Column("embedding_model", sa.String(128), nullable=False, server_default="hashing-512"))
        batch.create_index("ix_document_chunks_embedding_model", ["embedding_model"])


def downgrade() -> None:
    with op.batch_alter_table("document_chunks") as batch:
        batch.drop_index("ix_document_chunks_embedding_model")
        batch.drop_column("embedding_model")
