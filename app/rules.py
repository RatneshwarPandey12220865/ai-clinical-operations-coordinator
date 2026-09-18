"""Operational rules engine: detects workflow bottlenecks deterministically.

Findings deliberately contain no direct identifiers, so they can be passed to
an LLM as context without additional masking.
"""
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.models import Appointment, Document, DocumentStatus, Patient


@dataclass
class Finding:
    code: str
    severity: str  # low | medium | high
    message: str
    suggested_action: str
    owner_role: str
    patient_id: int
    appointment_id: int | None
    department_id: int
    days_until: float | None = None
    field: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _as_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def relative_time(dt: datetime, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    days = (_as_utc(dt) - now).total_seconds() / 86400
    if days < 0:
        return f"{abs(days):.0f} day(s) ago"
    if days < 1:
        return f"in {days * 24:.0f} hour(s)"
    return f"in {days:.0f} day(s)"


def evaluate_appointment(appt: Appointment, patient: Patient, has_documents: bool,
                         now: datetime | None = None) -> list[Finding]:
    now = now or datetime.now(timezone.utc)
    days = (_as_utc(appt.scheduled_at) - now).total_seconds() / 86400
    urgent = days <= 3
    base = dict(patient_id=patient.id, appointment_id=appt.id,
                department_id=appt.department_id, days_until=round(days, 1))
    findings: list[Finding] = []

    if appt.requires_preauth and appt.preauth_status != "approved":
        state = {"missing": "has not been submitted", "submitted": "is submitted but not yet approved",
                 "denied": "was denied"}.get(appt.preauth_status, f"is '{appt.preauth_status}'")
        findings.append(Finding(
            "MISSING_PREAUTH", "high" if appt.preauth_status in ("missing", "denied") or urgent else "medium",
            f"Pre-authorization for {appt.appointment_type} {state}.",
            "Submit or escalate the pre-authorization request with the payer.", "billing",
            field="preauthorization", **base))

    for lab in sorted(set(appt.required_labs or []) - set(appt.completed_labs or [])):
        findings.append(Finding(
            "INCOMPLETE_LABS", "high" if urgent else "medium",
            f"Required lab '{lab}' has no result on file.",
            f"Order or obtain the {lab} result before the visit.", "clinician",
            field=f"lab:{lab}", **base))

    for form in sorted(set(appt.required_forms or []) - set(appt.completed_forms or [])):
        findings.append(Finding(
            "MISSING_FORM", "medium", f"Required form '{form}' is not completed.",
            f"Send the {form} form to the patient for completion.", "patient",
            field=f"form:{form}", **base))

    if appt.requires_referral and not appt.referral_received:
        findings.append(Finding(
            "MISSING_REFERRAL", "high" if urgent else "medium", "Referral letter has not been received.",
            "Request the referral from the referring provider.", "coordinator",
            field="referral", **base))

    if not patient.insurance_provider or not patient.insurance_member_id:
        findings.append(Finding(
            "MISSING_INSURANCE", "medium", "Insurance details are incomplete.",
            "Collect and verify insurance information.", "coordinator",
            field="insurance", **base))

    if not patient.phone and not patient.email:
        findings.append(Finding(
            "MISSING_CONTACT", "low", "No phone or email on file for appointment reminders.",
            "Collect contact details at next interaction.", "coordinator",
            field="contact", **base))

    if not has_documents:
        findings.append(Finding(
            "NO_CLINICAL_DOCS", "low", "No clinical documents have been indexed for this patient.",
            "Upload recent clinical summaries or referral notes.", "coordinator",
            field="documents", **base))
    return findings


def find_bottlenecks(db: Session, department_ids: list[int] | None, window_days: int,
                     patient_id: int | None = None, now: datetime | None = None) -> list[Finding]:
    """Scan upcoming appointments within `window_days`. `department_ids=None` means all."""
    now = now or datetime.now(timezone.utc)
    q = db.query(Appointment).filter(
        Appointment.status == "scheduled",
        Appointment.scheduled_at >= now - timedelta(hours=1),
        Appointment.scheduled_at <= now + timedelta(days=window_days),
    )
    if department_ids is not None:
        q = q.filter(Appointment.department_id.in_(department_ids))
    if patient_id is not None:
        q = q.filter(Appointment.patient_id == patient_id)

    docs_by_patient = {
        pid for (pid,) in db.query(Document.patient_id).filter(Document.status == DocumentStatus.INDEXED).distinct()
    }
    findings: list[Finding] = []
    for appt in q.order_by(Appointment.scheduled_at).all():
        findings += evaluate_appointment(appt, appt.patient, appt.patient_id in docs_by_patient, now)
    order = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda f: (order[f.severity], f.days_until or 0))
    return findings
