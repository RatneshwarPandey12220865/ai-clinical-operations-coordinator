from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.audit import log_event
from app.database import get_db
from app.models import Appointment, Patient, Role, User
from app.rbac import Permission, get_authorized_patient, require
from app.schemas import AppointmentCreate, AppointmentOut, AppointmentUpdate, PatientCreate, PatientDetail, PatientOut
from app.security import blind_index

router = APIRouter(prefix="/api", tags=["patients"])


@router.get("/patients", response_model=list[PatientOut])
def list_patients(request: Request, mrn: str | None = None, db: Session = Depends(get_db),
                  user: User = Depends(require(Permission.PATIENT_READ))):
    q = db.query(Patient)
    if user.role != Role.ADMIN:
        q = q.filter(Patient.department_id == user.department_id)
    if mrn:
        q = q.filter(Patient.mrn_index == blind_index(mrn))
    patients = sorted(q.all(), key=lambda p: (p.last_name.lower(), p.first_name.lower()))
    log_event(db, user, "patient_list", "patient", None, {"count": len(patients), "mrn_search": bool(mrn)},
              request=request)
    return patients


@router.get("/patients/{patient_id}", response_model=PatientDetail)
def get_patient(patient_id: int, request: Request, db: Session = Depends(get_db),
                user: User = Depends(require(Permission.PATIENT_READ))):
    patient = get_authorized_patient(db, user, patient_id)
    log_event(db, user, "patient_view", "patient", patient.id, request=request)
    patient.appointments.sort(key=lambda a: a.scheduled_at)
    return patient


@router.post("/patients", response_model=PatientOut, status_code=201)
def create_patient(body: PatientCreate, request: Request, db: Session = Depends(get_db),
                   user: User = Depends(require(Permission.PATIENT_WRITE))):
    dept = body.department_id if user.role == Role.ADMIN and body.department_id else user.department_id
    if dept is None:
        raise HTTPException(422, "department_id is required")
    if db.query(Patient).filter(Patient.mrn_index == blind_index(body.mrn)).first():
        raise HTTPException(409, "MRN already exists")
    patient = Patient(**body.model_dump(exclude={"department_id"}), department_id=dept,
                      mrn_index=blind_index(body.mrn))
    db.add(patient)
    db.commit()
    log_event(db, user, "patient_created", "patient", patient.id, request=request)
    return patient


@router.post("/patients/{patient_id}/appointments", response_model=AppointmentOut, status_code=201)
def create_appointment(patient_id: int, body: AppointmentCreate, request: Request, db: Session = Depends(get_db),
                       user: User = Depends(require(Permission.PATIENT_WRITE))):
    patient = get_authorized_patient(db, user, patient_id)
    appt = Appointment(**body.model_dump(), patient_id=patient.id, department_id=patient.department_id)
    db.add(appt)
    db.commit()
    log_event(db, user, "appointment_created", "appointment", appt.id, {"patient_id": patient.id}, request=request)
    return appt


@router.patch("/appointments/{appointment_id}", response_model=AppointmentOut)
def update_appointment(appointment_id: int, body: AppointmentUpdate, request: Request,
                       db: Session = Depends(get_db), user: User = Depends(require(Permission.PATIENT_WRITE))):
    appt = db.get(Appointment, appointment_id)
    if not appt:
        raise HTTPException(404, "Appointment not found")
    get_authorized_patient(db, user, appt.patient_id)
    changes = body.model_dump(exclude_unset=True)
    for key, value in changes.items():
        setattr(appt, key, value)
    db.commit()
    log_event(db, user, "appointment_updated", "appointment", appt.id, {"fields": sorted(changes)}, request=request)
    return appt
