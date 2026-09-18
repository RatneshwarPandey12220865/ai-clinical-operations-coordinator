"""Integration provenance (FHIR/HL7 source + external id) and RAG quality evaluations.

Revision ID: 0002
Revises: 0001
Create Date: 2026-09-19
"""
import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

TABLES = ("patients", "appointments", "documents")


def upgrade() -> None:
    for table in TABLES:
        with op.batch_alter_table(table) as batch:
            batch.add_column(sa.Column("source", sa.String(16), nullable=False, server_default="manual"))
            batch.add_column(sa.Column("external_id", sa.String(128), nullable=True))
            batch.create_index(f"ix_{table}_external_id", ["external_id"])

    op.create_table(
        "evaluations",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("task_id", sa.Integer(), sa.ForeignKey("ai_tasks.id"), nullable=False),
        sa.Column("stage", sa.String(16), nullable=False),
        sa.Column("evaluator", sa.String(32), nullable=False),
        sa.Column("faithfulness", sa.Float(), nullable=True),
        sa.Column("answer_relevancy", sa.Float(), nullable=True),
        sa.Column("context_precision", sa.Float(), nullable=True),
        sa.Column("context_recall", sa.Float(), nullable=True),
        sa.Column("answer_correctness", sa.Float(), nullable=True),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_evaluations_task_id", "evaluations", ["task_id"])


def downgrade() -> None:
    op.drop_index("ix_evaluations_task_id", table_name="evaluations")
    op.drop_table("evaluations")
    for table in TABLES:
        with op.batch_alter_table(table) as batch:
            batch.drop_index(f"ix_{table}_external_id")
            batch.drop_column("external_id")
            batch.drop_column("source")
