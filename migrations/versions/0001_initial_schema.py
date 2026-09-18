"""Initial schema: users, RBAC, patients, appointments, documents, vector chunks, AI tasks, audit log.

Encrypted columns (FLE) are stored as TEXT ciphertext.

Revision ID: 0001
Revises:
Create Date: 2026-09-19
"""
import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

ROLE = sa.Enum("ADMIN", "CLINICIAN", "COORDINATOR", "AUDITOR", name="role")
TASK_TYPE = sa.Enum("SUMMARY", "MISSING_INFO", "ADMIN_NOTE", name="tasktype")
TASK_STATUS = sa.Enum("QUEUED", "RUNNING", "PENDING_REVIEW", "APPROVED", "REJECTED", "FAILED", name="taskstatus")
DOC_STATUS = sa.Enum("PROCESSING", "INDEXED", "FAILED", name="documentstatus")
TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "departments",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(100), nullable=False, unique=True),
    )
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("username", sa.String(64), nullable=False),
        sa.Column("full_name", sa.String(128), nullable=False),
        sa.Column("hashed_password", sa.String(128), nullable=False),
        sa.Column("role", ROLE, nullable=False),
        sa.Column("department_id", sa.Integer(), sa.ForeignKey("departments.id"), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", TS, nullable=False),
    )
    op.create_index("ix_users_username", "users", ["username"], unique=True)

    op.create_table(
        "patients",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("mrn", sa.Text(), nullable=False),
        sa.Column("mrn_index", sa.String(64), nullable=False),
        sa.Column("first_name", sa.Text(), nullable=False),
        sa.Column("last_name", sa.Text(), nullable=False),
        sa.Column("dob", sa.Text(), nullable=False),
        sa.Column("phone", sa.Text(), nullable=True),
        sa.Column("email", sa.Text(), nullable=True),
        sa.Column("address", sa.Text(), nullable=True),
        sa.Column("insurance_provider", sa.String(128), nullable=True),
        sa.Column("insurance_member_id", sa.Text(), nullable=True),
        sa.Column("department_id", sa.Integer(), sa.ForeignKey("departments.id"), nullable=False),
        sa.Column("created_at", TS, nullable=False),
    )
    op.create_index("ix_patients_mrn_index", "patients", ["mrn_index"], unique=True)

    op.create_table(
        "appointments",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("patient_id", sa.Integer(), sa.ForeignKey("patients.id"), nullable=False),
        sa.Column("department_id", sa.Integer(), sa.ForeignKey("departments.id"), nullable=False),
        sa.Column("scheduled_at", TS, nullable=False),
        sa.Column("appointment_type", sa.String(128), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("requires_preauth", sa.Boolean(), nullable=False),
        sa.Column("preauth_status", sa.String(32), nullable=False),
        sa.Column("requires_referral", sa.Boolean(), nullable=False),
        sa.Column("referral_received", sa.Boolean(), nullable=False),
        sa.Column("required_labs", sa.JSON(), nullable=False),
        sa.Column("completed_labs", sa.JSON(), nullable=False),
        sa.Column("required_forms", sa.JSON(), nullable=False),
        sa.Column("completed_forms", sa.JSON(), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
    )
    op.create_index("ix_appointments_patient_id", "appointments", ["patient_id"])
    op.create_index("ix_appointments_scheduled_at", "appointments", ["scheduled_at"])

    op.create_table(
        "documents",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("patient_id", sa.Integer(), sa.ForeignKey("patients.id"), nullable=True),
        sa.Column("department_id", sa.Integer(), sa.ForeignKey("departments.id"), nullable=False),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("doc_type", sa.String(64), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=True),
        sa.Column("masked_text", sa.Text(), nullable=True),
        sa.Column("phi_entities_found", sa.Integer(), nullable=False),
        sa.Column("phi_map", sa.Text(), nullable=True),
        sa.Column("status", DOC_STATUS, nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("uploaded_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("created_at", TS, nullable=False),
    )
    op.create_index("ix_documents_patient_id", "documents", ["patient_id"])

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("document_id", sa.Integer(), sa.ForeignKey("documents.id"), nullable=False),
        sa.Column("patient_id", sa.Integer(), nullable=True),
        sa.Column("department_id", sa.Integer(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("embedding", sa.JSON(), nullable=False),
    )
    op.create_index("ix_document_chunks_document_id", "document_chunks", ["document_id"])
    op.create_index("ix_document_chunks_patient_id", "document_chunks", ["patient_id"])
    op.create_index("ix_document_chunks_department_id", "document_chunks", ["department_id"])

    op.create_table(
        "ai_tasks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("task_type", TASK_TYPE, nullable=False),
        sa.Column("status", TASK_STATUS, nullable=False),
        sa.Column("patient_id", sa.Integer(), sa.ForeignKey("patients.id"), nullable=True),
        sa.Column("appointment_id", sa.Integer(), sa.ForeignKey("appointments.id"), nullable=True),
        sa.Column("department_id", sa.Integer(), sa.ForeignKey("departments.id"), nullable=False),
        sa.Column("requested_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("instructions", sa.Text(), nullable=True),
        sa.Column("llm_provider", sa.String(64), nullable=True),
        sa.Column("prompt_masked", sa.Text(), nullable=True),
        sa.Column("retrieved_chunk_ids", sa.JSON(), nullable=False),
        sa.Column("phi_map", sa.Text(), nullable=True),
        sa.Column("ai_output", sa.JSON(), nullable=True),
        sa.Column("guardrail_flags", sa.JSON(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("reviewer_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=True),
        sa.Column("review_comment", sa.Text(), nullable=True),
        sa.Column("final_output", sa.JSON(), nullable=True),
        sa.Column("was_modified", sa.Boolean(), nullable=False),
        sa.Column("edit_similarity", sa.Float(), nullable=True),
        sa.Column("created_at", TS, nullable=False),
        sa.Column("completed_at", TS, nullable=True),
        sa.Column("reviewed_at", TS, nullable=True),
    )
    op.create_index("ix_ai_tasks_status", "ai_tasks", ["status"])
    op.create_index("ix_ai_tasks_patient_id", "ai_tasks", ["patient_id"])
    op.create_index("ix_ai_tasks_department_id", "ai_tasks", ["department_id"])

    op.create_table(
        "audit_logs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("timestamp", TS, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=True),
        sa.Column("username", sa.String(64), nullable=True),
        sa.Column("action", sa.String(64), nullable=False),
        sa.Column("resource_type", sa.String(64), nullable=True),
        sa.Column("resource_id", sa.String(64), nullable=True),
        sa.Column("outcome", sa.String(16), nullable=False),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.Column("ip_address", sa.String(64), nullable=True),
        sa.Column("prev_hash", sa.String(64), nullable=False),
        sa.Column("entry_hash", sa.String(64), nullable=False),
    )
    op.create_index("ix_audit_logs_timestamp", "audit_logs", ["timestamp"])
    op.create_index("ix_audit_logs_user_id", "audit_logs", ["user_id"])
    op.create_index("ix_audit_logs_action", "audit_logs", ["action"])


def downgrade() -> None:
    for table in ("audit_logs", "ai_tasks", "document_chunks", "documents", "appointments", "patients",
                  "users", "departments"):
        op.drop_table(table)
    bind = op.get_bind()
    for enum in (DOC_STATUS, TASK_STATUS, TASK_TYPE, ROLE):
        enum.drop(bind, checkfirst=True)
