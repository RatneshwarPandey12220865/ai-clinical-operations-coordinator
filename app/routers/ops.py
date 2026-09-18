"""Operational rules engine endpoints and audit trail access."""
from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from sqlalchemy.orm import Session

from app.audit import log_event, verify_chain
from app.config import get_settings
from app.database import get_db
from app.models import AITask, Appointment, AuditLog, Patient, Role, TaskStatus, TaskType, User
from app.rbac import Permission, has_permission, require
from app.rules import find_bottlenecks
from app.schemas import AuditOut, FindingOut, ScanResult
from app.workflows import create_task

router = APIRouter(prefix="/api", tags=["operations & audit"])


def _scope(user: User) -> list[int] | None:
    return None if user.role == Role.ADMIN else [user.department_id]


@router.get("/rules/bottlenecks", response_model=list[FindingOut])
def bottlenecks(window_days: int | None = None, severity: str | None = None, db: Session = Depends(get_db),
                user: User = Depends(require(Permission.RULES_RUN))):
    findings = find_bottlenecks(db, _scope(user), window_days or get_settings().bottleneck_window_days)
    if severity:
        findings = [f for f in findings if f.severity == severity]
    show_phi = has_permission(user, Permission.PHI_VIEW)
    names = {}
    out = []
    for f in findings:
        if show_phi and f.patient_id not in names:
            p = db.get(Patient, f.patient_id)
            names[f.patient_id] = f"{p.full_name} ({p.mrn})"
        out.append(FindingOut(**f.to_dict(), patient_label=names.get(f.patient_id, f"Patient #{f.patient_id}")))
    return out


@router.post("/rules/scan", response_model=ScanResult)
def scan_and_queue(request: Request, background: BackgroundTasks, window_days: int | None = None,
                   db: Session = Depends(get_db), user: User = Depends(require(Permission.AI_RUN))):
    """Run the rules engine and queue a missing-info AI task for every appointment with
    a high-severity gap that doesn't already have one awaiting review."""
    findings = find_bottlenecks(db, _scope(user), window_days or get_settings().bottleneck_window_days)
    flagged = sorted({f.appointment_id for f in findings if f.severity == "high" and f.appointment_id})
    created = []
    for appt_id in flagged:
        exists = db.query(AITask).filter(
            AITask.appointment_id == appt_id, AITask.task_type == TaskType.MISSING_INFO,
            AITask.status.in_([TaskStatus.QUEUED, TaskStatus.RUNNING, TaskStatus.PENDING_REVIEW]),
        ).first()
        if exists:
            continue
        appt = db.get(Appointment, appt_id)
        task = create_task(db, user, TaskType.MISSING_INFO, appt.patient, appt,
                           "Automated pre-visit readiness scan.", background)
        created.append(task.id)
    log_event(db, user, "rules_scan", "appointment", None,
              {"findings": len(findings), "flagged": flagged, "tasks_created": created}, request=request)
    return ScanResult(findings=len(findings), appointments_flagged=len(flagged), tasks_created=created)


@router.get("/audit", response_model=list[AuditOut])
def audit_log(action: str | None = None, user_id: int | None = None, resource_type: str | None = None,
              since: datetime | None = None, limit: int = 200, db: Session = Depends(get_db),
              _: User = Depends(require(Permission.AUDIT_READ))):
    q = db.query(AuditLog)
    if action:
        q = q.filter(AuditLog.action == action)
    if user_id is not None:
        q = q.filter(AuditLog.user_id == user_id)
    if resource_type:
        q = q.filter(AuditLog.resource_type == resource_type)
    if since:
        q = q.filter(AuditLog.timestamp >= since)
    return q.order_by(AuditLog.id.desc()).limit(min(limit, 1000)).all()


@router.get("/audit/verify")
def audit_verify(db: Session = Depends(get_db), _: User = Depends(require(Permission.AUDIT_READ))):
    return verify_chain(db)
