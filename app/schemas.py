"""API request/response models."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models import DocumentStatus, Role, TaskStatus, TaskType


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: Role
    username: str


class DepartmentOut(ORM):
    id: int
    name: str


class UserOut(ORM):
    id: int
    username: str
    full_name: str
    role: Role
    department_id: int | None
    is_active: bool


class MeOut(UserOut):
    permissions: list[str]
    department_name: str | None


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    full_name: str
    password: str = Field(min_length=8)
    role: Role
    department_id: int | None = None


class AppointmentOut(ORM):
    id: int
    patient_id: int
    department_id: int
    scheduled_at: datetime
    appointment_type: str
    status: str
    requires_preauth: bool
    preauth_status: str
    requires_referral: bool
    referral_received: bool
    required_labs: list[str]
    completed_labs: list[str]
    required_forms: list[str]
    completed_forms: list[str]


class AppointmentCreate(BaseModel):
    scheduled_at: datetime
    appointment_type: str
    requires_preauth: bool = False
    preauth_status: str = "not_required"
    requires_referral: bool = False
    referral_received: bool = False
    required_labs: list[str] = []
    completed_labs: list[str] = []
    required_forms: list[str] = []
    completed_forms: list[str] = []


class AppointmentUpdate(BaseModel):
    status: str | None = None
    preauth_status: Literal["not_required", "missing", "submitted", "approved", "denied"] | None = None
    referral_received: bool | None = None
    completed_labs: list[str] | None = None
    completed_forms: list[str] | None = None


class PatientOut(ORM):
    id: int
    mrn: str
    first_name: str
    last_name: str
    dob: str
    phone: str | None
    email: str | None
    address: str | None
    insurance_provider: str | None
    insurance_member_id: str | None
    department_id: int


class PatientDetail(PatientOut):
    appointments: list[AppointmentOut]


class PatientCreate(BaseModel):
    mrn: str
    first_name: str
    last_name: str
    dob: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    phone: str | None = None
    email: str | None = None
    address: str | None = None
    insurance_provider: str | None = None
    insurance_member_id: str | None = None
    department_id: int | None = None


class DocumentOut(ORM):
    id: int
    patient_id: int | None
    department_id: int
    filename: str
    doc_type: str
    status: DocumentStatus
    phi_entities_found: int
    error: str | None
    created_at: datetime


class DocumentDetail(DocumentOut):
    text: str | None
    revealed: bool


class TaskCreate(BaseModel):
    task_type: TaskType
    patient_id: int
    appointment_id: int | None = None
    instructions: str | None = Field(default=None, max_length=2000)


class TaskOut(ORM):
    id: int
    task_type: TaskType
    status: TaskStatus
    patient_id: int | None
    appointment_id: int | None
    department_id: int
    requested_by: int
    llm_provider: str | None
    guardrail_flags: list[str]
    retrieved_chunk_ids: list[int]
    ai_output: dict | None
    final_output: dict | None
    reviewer_id: int | None
    review_comment: str | None
    was_modified: bool
    edit_similarity: float | None
    error: str | None
    created_at: datetime
    completed_at: datetime | None
    reviewed_at: datetime | None
    revealed: bool = False
    patient_label: str | None = None


class EvaluationOut(ORM):
    id: int
    task_id: int
    stage: str
    evaluator: str
    faithfulness: float | None
    answer_relevancy: float | None
    context_precision: float | None
    context_recall: float | None
    answer_correctness: float | None
    details: dict
    created_at: datetime


class TaskDetail(TaskOut):
    prompt_masked: str | None
    evaluations: list[EvaluationOut] = []


class ReviewDecision(BaseModel):
    action: Literal["approve", "modify", "reject"]
    modified_output: dict | None = None
    comment: str | None = Field(default=None, max_length=2000)


class FindingOut(BaseModel):
    code: str
    severity: str
    message: str
    suggested_action: str
    owner_role: str
    patient_id: int
    appointment_id: int | None
    department_id: int
    days_until: float | None
    field: str | None
    patient_label: str | None = None


class ScanResult(BaseModel):
    findings: int
    appointments_flagged: int
    tasks_created: list[int]


class AuditOut(ORM):
    id: int
    timestamp: datetime
    user_id: int | None
    username: str | None
    action: str
    resource_type: str | None
    resource_id: str | None
    outcome: str
    details: dict
    ip_address: str | None
    entry_hash: str


class EvaluationRun(BaseModel):
    task_ids: list[int] | None = None  # None = every task with output in scope
    mode: Literal["heuristic", "llm"] | None = None


class HL7Submit(BaseModel):
    message: str = Field(min_length=8, max_length=1_000_000)


class FHIRSync(BaseModel):
    mrn: str | None = None
    fhir_patient_id: str | None = None
