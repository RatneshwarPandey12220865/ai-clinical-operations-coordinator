"""Structured output contracts. Every LLM response must validate against one of these."""
from typing import Literal

from pydantic import BaseModel, Field

from app.models import TaskType


class ClinicalSummary(BaseModel):
    """Administrative summary of existing documentation. Not a diagnosis."""

    summary: str = Field(description="3-6 sentence neutral summary of what the source documents state.")
    key_points: list[str] = Field(default_factory=list, description="Facts stated in the documents, each citing its source like [doc:ID].")
    pending_items: list[str] = Field(default_factory=list, description="Open administrative/operational items mentioned in the documents.")
    sources: list[str] = Field(default_factory=list, description="Source chunk references used, e.g. ['doc:3#0'].")


class MissingItem(BaseModel):
    field: str = Field(description="Short identifier, e.g. 'preauthorization', 'lab:CBC', 'insurance'.")
    description: str
    severity: Literal["low", "medium", "high"]
    suggested_action: str
    owner_role: Literal["coordinator", "clinician", "billing", "patient"] = "coordinator"


class MissingInfoReport(BaseModel):
    items: list[MissingItem] = Field(default_factory=list)
    ready_for_appointment: bool
    rationale: str


class AdminNoteDraft(BaseModel):
    subject: str
    body: str = Field(description="Professional administrative note. No diagnoses or treatment advice.")
    recipient_role: Literal["coordinator", "clinician", "billing", "patient", "front_desk"]
    action_items: list[str] = Field(default_factory=list)


SCHEMAS: dict[TaskType, type[BaseModel]] = {
    TaskType.SUMMARY: ClinicalSummary,
    TaskType.MISSING_INFO: MissingInfoReport,
    TaskType.ADMIN_NOTE: AdminNoteDraft,
}
