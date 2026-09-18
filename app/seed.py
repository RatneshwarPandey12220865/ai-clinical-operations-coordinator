"""Demo data: departments, users for every role, patients, appointments, documents.

All people and records here are fictional.
"""
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.models import Appointment, Department, Document, Patient, Role, User
from app.rag.store import ingest_document
from app.security import blind_index, hash_password

DEMO_PASSWORD = "Password123!"

USERS = [
    ("admin", "System Administrator", Role.ADMIN, None),
    ("dr.patel", "Dr. Anika Patel", Role.CLINICIAN, "Cardiology"),
    ("coord.rivera", "Sam Rivera", Role.COORDINATOR, "Cardiology"),
    ("dr.okafor", "Dr. Chidi Okafor", Role.CLINICIAN, "Oncology"),
    ("coord.nguyen", "Linh Nguyen", Role.COORDINATOR, "Oncology"),
    ("auditor", "Compliance Auditor", Role.AUDITOR, None),
]

PATIENTS = [
    # mrn, first, last, dob, phone, email, address, insurer, member_id, dept
    ("MRN-100231", "Eleanor", "Whitfield", "1956-03-14", "(555) 201-3344", "e.whitfield@example.com",
     "42 Maple Street", "BlueCross", "BCX-883120", "Cardiology"),
    ("MRN-100232", "Marcus", "Delgado", "1971-11-02", "(555) 309-1188", None,
     "7 Harbor Road", None, None, "Cardiology"),
    ("MRN-100233", "Priya", "Raman", "1988-07-21", None, None,
     None, "Aetna", "AET-229341", "Cardiology"),
    ("MRN-200410", "Harold", "Jensen", "1949-01-30", "(555) 777-0021", "hjensen@example.com",
     "1180 Lake Avenue", "Medicare", "MCR-5521-A", "Oncology"),
    ("MRN-200411", "Sofia", "Marchetti", "1979-05-09", "(555) 610-4420", "sofia.m@example.com",
     "15 Orchard Lane", "UnitedHealth", "UHC-771002", "Oncology"),
]

# (patient_idx, days_from_now, type, preauth_req, preauth_status, referral_req, referral_rcvd,
#  required_labs, completed_labs, required_forms, completed_forms)
APPOINTMENTS = [
    (0, 2, "Cardiac catheterization", True, "missing", True, True,
     ["CBC", "BMP", "INR"], ["CBC"], ["Procedure consent"], []),
    (0, 30, "Cardiology follow-up", False, "not_required", False, False, [], [], [], []),
    (1, 4, "Echocardiogram", True, "submitted", True, False,
     ["Lipid panel"], [], ["Intake questionnaire"], ["Intake questionnaire"]),
    (2, 6, "New patient consult", False, "not_required", True, True,
     [], [], ["Intake questionnaire", "HIPAA acknowledgement"], ["HIPAA acknowledgement"]),
    (3, 1, "Chemotherapy infusion (cycle 3)", True, "approved", False, False,
     ["CBC", "CMP"], ["CMP"], [], []),
    (4, 5, "PET-CT staging scan", True, "denied", True, True,
     ["Creatinine"], ["Creatinine"], ["Imaging consent"], ["Imaging consent"]),
]

DOCUMENTS = [
    (0, "discharge_summary_whitfield.txt", "discharge_summary", """DISCHARGE SUMMARY
Patient: Eleanor Whitfield    MRN: MRN-100231    DOB: 03/14/1956
Phone: (555) 201-3344    Address: 42 Maple Street, Springfield, IL 62704

Admitted on 2026-08-02 with chest discomfort; discharged 2026-08-05 in stable condition.
Documented history includes hypertension and type 2 diabetes. Echocardiogram during admission was reported by
the cardiology team. Home medications were reconciled by pharmacy prior to discharge.

Follow-up: Cardiac catheterization scheduled with Dr. Patel. Pre-authorization request is pending with the payer.
Outstanding: BMP and INR must be drawn before the procedure. Procedure consent form not yet signed.
Care coordinator to confirm transport arrangements with the patient's daughter, Mrs. Clara Whitfield, at 555-201-9876.
"""),
    (1, "referral_request_delgado.txt", "referral", """REFERRAL NOTE
Re: Marcus Delgado, DOB 11/02/1971, MRN-100232.
Primary care requests cardiology evaluation for exertional shortness of breath.
Echocardiogram requested. The formal referral letter will follow by fax; awaiting signed copy.
Insurance information was not provided at the time of referral. Lipid panel pending.
"""),
    (3, "oncology_progress_jensen.txt", "progress_note", """ONCOLOGY PROGRESS NOTE
Patient: Harold Jensen (MRN-200410), seen 2026-09-10.
Cycle 2 infusion completed without documented complications. Cycle 3 is scheduled.
Pre-infusion CBC is required and not yet on file. CMP resulted and reviewed by the care team.
Patient requested a Tuesday morning slot; contact hjensen@example.com for scheduling changes.
"""),
    (4, "imaging_auth_marchetti.txt", "authorization", """PRIOR AUTHORIZATION CORRESPONDENCE
Member: Sofia Marchetti, ID UHC-771002.
Request for PET-CT was denied on 09/12/2026 pending additional documentation of prior imaging.
Peer-to-peer review may be requested within 14 days. Coordinator to gather prior CT reports and resubmit.
"""),
]


def seed(db: Session) -> bool:
    if db.query(User).first():
        return False
    depts = {name: Department(name=name) for name in ("Cardiology", "Oncology", "Orthopedics")}
    db.add_all(depts.values())
    db.flush()

    pw = hash_password(DEMO_PASSWORD)
    users = {}
    for username, full_name, role, dept in USERS:
        users[username] = User(username=username, full_name=full_name, role=role, hashed_password=pw,
                               department_id=depts[dept].id if dept else None)
    db.add_all(users.values())

    patients = []
    for mrn, first, last, dob, phone, email, addr, insurer, member, dept in PATIENTS:
        patients.append(Patient(mrn=mrn, mrn_index=blind_index(mrn), first_name=first, last_name=last, dob=dob,
                                phone=phone, email=email, address=addr, insurance_provider=insurer,
                                insurance_member_id=member, department_id=depts[dept].id))
    db.add_all(patients)
    db.flush()

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    for (idx, days, kind, pa_req, pa_status, ref_req, ref_rcvd, labs, done_labs, forms, done_forms) in APPOINTMENTS:
        p = patients[idx]
        db.add(Appointment(patient_id=p.id, department_id=p.department_id,
                           scheduled_at=now + timedelta(days=days, hours=9), appointment_type=kind,
                           requires_preauth=pa_req, preauth_status=pa_status, requires_referral=ref_req,
                           referral_received=ref_rcvd, required_labs=labs, completed_labs=done_labs,
                           required_forms=forms, completed_forms=done_forms))
    db.commit()

    for idx, filename, doc_type, text in DOCUMENTS:
        p = patients[idx]
        uploader = users["coord.rivera"] if p.department_id == depts["Cardiology"].id else users["coord.nguyen"]
        doc = Document(patient_id=p.id, department_id=p.department_id, filename=filename,
                       doc_type=doc_type, uploaded_by=uploader.id)
        db.add(doc)
        db.commit()
        ingest_document(db, doc, text)
    return True
