"""Shared helpers for inbound integrations (FHIR, HL7 v2).

All inbound feeds go through the same department scoping as the REST API:
a non-admin integration user can only create or update records in their own department.
"""
from dataclasses import asdict, dataclass, field

from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Appointment, Department, Document, Patient, User
from app.rag.store import ingest_document
from app.rbac import GLOBAL_SCOPE_ROLES
from app.security import blind_index


class IntegrationError(ValueError):
    """Raised for input that cannot be mapped (reported back to the sender)."""


class OutOfScope(IntegrationError):
    pass


@dataclass
class ImportReport:
    patients_created: int = 0
    patients_updated: int = 0
    appointments_created: int = 0
    appointments_updated: int = 0
    labs_completed: int = 0
    documents_ingested: int = 0
    skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def resolve_department(db: Session, user: User, name: str | None, fallback_id: int | None = None) -> Department:
    """Map a free-text department/specialty/location to a Department, enforcing the user's scope."""
    scoped = user.role not in GLOBAL_SCOPE_ROLES
    if name:
        wanted = name.strip().lower()
        for d in db.query(Department).all():
            if d.name.lower() == wanted or d.name.lower() in wanted:
                if scoped and d.id != user.department_id:
                    raise OutOfScope(f"Department '{d.name}' is outside the integration user's scope")
                return d
    if fallback_id is not None:
        dept = db.get(Department, fallback_id)
    elif scoped:
        dept = db.get(Department, user.department_id)
    else:
        default = get_settings().integration_default_department
        dept = db.query(Department).filter(Department.name == default).first()
    if dept is None:
        raise IntegrationError(f"Cannot resolve department for '{name}'")
    if scoped and dept.id != user.department_id:
        raise OutOfScope(f"Department '{dept.name}' is outside the integration user's scope")
    return dept


def find_patient_by_mrn(db: Session, mrn: str) -> Patient | None:
    return db.query(Patient).filter(Patient.mrn_index == blind_index(mrn)).first()


def upsert_patient(db: Session, user: User, report: ImportReport, *, mrn: str, source: str,
                   external_id: str | None, department_hint: str | None = None, **fields) -> Patient:
    """Create or update a patient keyed by MRN. `None` values never overwrite existing data."""
    if not mrn:
        raise IntegrationError("Patient has no MRN identifier")
    patient = find_patient_by_mrn(db, mrn)
    if patient:
        if user.role not in GLOBAL_SCOPE_ROLES and patient.department_id != user.department_id:
            raise OutOfScope("Patient belongs to another department")
        for key, value in fields.items():
            if value not in (None, ""):
                setattr(patient, key, value)
        patient.external_id = patient.external_id or external_id
        report.patients_updated += 1
    else:
        missing = [k for k in ("first_name", "last_name", "dob") if not fields.get(k)]
        if missing:
            raise IntegrationError(f"Cannot create patient; missing {missing}")
        dept = resolve_department(db, user, department_hint)
        patient = Patient(mrn=mrn, mrn_index=blind_index(mrn), department_id=dept.id, source=source,
                          external_id=external_id, **{k: v for k, v in fields.items() if v not in (None, "")})
        db.add(patient)
        report.patients_created += 1
    db.flush()
    return patient


def upsert_appointment(db: Session, report: ImportReport, patient: Patient, *, source: str, external_id: str,
                       department_id: int, **fields) -> Appointment:
    appt = db.query(Appointment).filter(Appointment.source == source,
                                        Appointment.external_id == external_id).first()
    if appt:
        if appt.patient_id != patient.id:
            raise IntegrationError(f"Appointment {external_id} is linked to a different patient")
        for key, value in fields.items():
            if value is not None:
                setattr(appt, key, value)
        report.appointments_updated += 1
    else:
        appt = Appointment(patient_id=patient.id, department_id=department_id, source=source,
                           external_id=external_id, **{k: v for k, v in fields.items() if v is not None})
        db.add(appt)
        report.appointments_created += 1
    db.flush()
    return appt


def mark_lab_completed(db: Session, report: ImportReport, patient: Patient, lab_name: str) -> int:
    """Record a resulted lab against every scheduled appointment of the patient that requires it."""
    wanted = lab_name.strip().lower()
    updated = 0
    for appt in db.query(Appointment).filter(Appointment.patient_id == patient.id,
                                             Appointment.status == "scheduled").all():
        match = next((lab for lab in appt.required_labs or [] if lab.lower() == wanted), None)
        if match and match not in (appt.completed_labs or []):
            appt.completed_labs = [*(appt.completed_labs or []), match]  # reassign so the JSON change is tracked
            updated += 1
    report.labs_completed += updated
    return updated


def ingest_external_document(db: Session, user: User, report: ImportReport, patient: Patient, *, source: str,
                             external_id: str, filename: str, doc_type: str, text: str) -> Document | None:
    existing = db.query(Document).filter(Document.source == source, Document.external_id == external_id).first()
    if existing:
        report.skipped.append(f"document {external_id} already ingested")
        return None
    if not text.strip():
        raise IntegrationError(f"Document {external_id} has no text content")
    doc = Document(patient_id=patient.id, department_id=patient.department_id, filename=filename[:255],
                   doc_type=doc_type[:64], uploaded_by=user.id, source=source, external_id=external_id)
    db.add(doc)
    db.commit()
    ingest_document(db, doc, text)
    report.documents_ingested += 1
    return doc
