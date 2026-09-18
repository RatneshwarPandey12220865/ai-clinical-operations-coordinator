from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from app.audit import log_event
from app.config import get_settings
from app.database import SessionLocal, get_db
from app.models import Document, Role, User
from app.rag.parser import UnsupportedDocument, extract_text
from app.rag.store import ingest_document
from app.rbac import Permission, can_access_department, get_authorized_patient, has_permission, require
from app.schemas import DocumentDetail, DocumentOut

router = APIRouter(prefix="/api/documents", tags=["documents"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def _ingest_in_background(document_id: int, raw_text: str) -> None:
    db = SessionLocal()
    try:
        ingest_document(db, db.get(Document, document_id), raw_text)
    finally:
        db.close()


@router.post("", response_model=DocumentOut, status_code=202)
async def upload_document(request: Request, background: BackgroundTasks,
                          file: UploadFile = File(...), patient_id: int = Form(...),
                          doc_type: str = Form("clinical_note"), db: Session = Depends(get_db),
                          user: User = Depends(require(Permission.DOCUMENT_UPLOAD))):
    patient = get_authorized_patient(db, user, patient_id)
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (10 MB max)")
    try:
        raw_text = extract_text(file.filename or "upload.txt", data)
    except UnsupportedDocument as exc:
        raise HTTPException(415, str(exc)) from exc

    doc = Document(patient_id=patient.id, department_id=patient.department_id, filename=file.filename,
                   doc_type=doc_type, uploaded_by=user.id)
    db.add(doc)
    db.commit()
    log_event(db, user, "document_uploaded", "document", doc.id,
              {"patient_id": patient.id, "doc_type": doc_type, "bytes": len(data)}, request=request)

    if get_settings().task_execution == "background":
        background.add_task(_ingest_in_background, doc.id, raw_text)
    else:
        doc = ingest_document(db, doc, raw_text)
    return doc


@router.get("", response_model=list[DocumentOut])
def list_documents(patient_id: int | None = None, db: Session = Depends(get_db),
                   user: User = Depends(require(Permission.DOCUMENT_READ))):
    q = db.query(Document)
    if user.role != Role.ADMIN:
        q = q.filter(Document.department_id == user.department_id)
    if patient_id is not None:
        q = q.filter(Document.patient_id == patient_id)
    return q.order_by(Document.created_at.desc()).all()


@router.get("/{document_id}", response_model=DocumentDetail)
def get_document(document_id: int, request: Request, reveal: bool = False, db: Session = Depends(get_db),
                 user: User = Depends(require(Permission.DOCUMENT_READ))):
    doc = db.get(Document, document_id)
    if not doc or not can_access_department(user, doc.department_id):
        raise HTTPException(404, "Document not found")
    revealed = reveal and has_permission(user, Permission.PHI_VIEW)
    log_event(db, user, "phi_view" if revealed else "document_view", "document", doc.id, request=request)
    return DocumentDetail(**DocumentOut.model_validate(doc).model_dump(),
                          text=doc.raw_text if revealed else doc.masked_text, revealed=revealed)
