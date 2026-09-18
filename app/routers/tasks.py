"""AI task submission and the human-in-the-loop review queue."""
from collections import defaultdict

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.audit import log_event
from app.database import get_db
from app.models import AITask, Appointment, Evaluation, Patient, TaskStatus, TaskType, User
from app.phi import unmask
from app.rbac import GLOBAL_SCOPE_ROLES, Permission, can_access_department, get_authorized_patient, has_permission, require
from app.schemas import EvaluationOut, ReviewDecision, TaskCreate, TaskDetail, TaskOut
from app.evaluation.service import evaluate_task_by_id
from app.workflows import create_task, decide

router = APIRouter(prefix="/api", tags=["ai tasks & review"])


def _serialize(db: Session, task: AITask, user: User, reveal: bool, detail: bool = False) -> TaskOut:
    model = TaskDetail if detail else TaskOut
    out = model.model_validate(task)
    if reveal and has_permission(user, Permission.PHI_VIEW):
        out.ai_output = unmask(task.ai_output, task.phi_map)
        out.final_output = unmask(task.final_output, task.phi_map)
        patient = db.get(Patient, task.patient_id) if task.patient_id else None
        out.patient_label = f"{patient.full_name} ({patient.mrn})" if patient else None
        out.revealed = True
    else:
        out.patient_label = f"Patient #{task.patient_id}"
    return out


def _get_task(db: Session, user: User, task_id: int) -> AITask:
    task = db.get(AITask, task_id)
    if not task or not can_access_department(user, task.department_id):
        raise HTTPException(404, "Task not found")
    return task


@router.post("/ai/tasks", response_model=TaskOut, status_code=202)
def submit_task(body: TaskCreate, background: BackgroundTasks, db: Session = Depends(get_db),
                user: User = Depends(require(Permission.AI_RUN))):
    patient = get_authorized_patient(db, user, body.patient_id)
    appt = None
    if body.appointment_id is not None:
        appt = db.get(Appointment, body.appointment_id)
        if not appt or appt.patient_id != patient.id:
            raise HTTPException(404, "Appointment not found for this patient")
    task = create_task(db, user, body.task_type, patient, appt, body.instructions, background)
    db.refresh(task)
    return _serialize(db, task, user, reveal=False)


@router.get("/reviews", response_model=list[TaskOut])
def review_queue(request: Request, status: str | None = TaskStatus.PENDING_REVIEW.value,
                 patient_id: int | None = None, reveal: bool = False, limit: int = 100,
                 db: Session = Depends(get_db), user: User = Depends(require(Permission.REVIEW_READ))):
    q = db.query(AITask)
    if user.role not in GLOBAL_SCOPE_ROLES:
        q = q.filter(AITask.department_id == user.department_id)
    if status:  # empty string means "all statuses"
        try:
            q = q.filter(AITask.status == TaskStatus(status))
        except ValueError:
            raise HTTPException(422, f"Unknown status: {status}") from None
    if patient_id is not None:
        q = q.filter(AITask.patient_id == patient_id)
    tasks = q.order_by(AITask.created_at.desc()).limit(min(limit, 500)).all()
    if reveal and has_permission(user, Permission.PHI_VIEW) and tasks:
        log_event(db, user, "phi_view", "ai_task", None, {"task_ids": [t.id for t in tasks]}, request=request)
    return [_serialize(db, t, user, reveal) for t in tasks]


@router.get("/reviews/metrics")
def review_metrics(db: Session = Depends(get_db), user: User = Depends(require(Permission.METRICS_READ))):
    """Feedback-loop metrics: how often humans accept, edit or reject AI drafts, per task type."""
    q = db.query(AITask)
    if user.role not in GLOBAL_SCOPE_ROLES:
        q = q.filter(AITask.department_id == user.department_id)
    stats: dict[str, dict] = defaultdict(lambda: {"total": 0, "approved": 0, "approved_unmodified": 0,
                                                   "modified": 0, "rejected": 0, "pending": 0, "failed": 0,
                                                   "flagged": 0, "_sims": []})
    for t in q.all():
        s = stats[t.task_type.value]
        s["total"] += 1
        s["flagged"] += bool(t.guardrail_flags)
        if t.status == TaskStatus.APPROVED:
            s["approved"] += 1
            s["modified" if t.was_modified else "approved_unmodified"] += 1
            if t.edit_similarity is not None:
                s["_sims"].append(t.edit_similarity)
        elif t.status == TaskStatus.REJECTED:
            s["rejected"] += 1
        elif t.status == TaskStatus.PENDING_REVIEW:
            s["pending"] += 1
        elif t.status == TaskStatus.FAILED:
            s["failed"] += 1
    result = {}
    for task_type in TaskType:
        s = stats[task_type.value]
        sims = s.pop("_sims")
        decided = s["approved"] + s["rejected"]
        s["acceptance_rate"] = round(s["approved_unmodified"] / decided, 3) if decided else None
        s["rejection_rate"] = round(s["rejected"] / decided, 3) if decided else None
        s["avg_edit_similarity"] = round(sum(sims) / len(sims), 3) if sims else None
        result[task_type.value] = s
    return result


@router.get("/reviews/{task_id}", response_model=TaskDetail)
def get_review(task_id: int, request: Request, reveal: bool = False, db: Session = Depends(get_db),
               user: User = Depends(require(Permission.REVIEW_READ))):
    task = _get_task(db, user, task_id)
    revealed = reveal and has_permission(user, Permission.PHI_VIEW)
    log_event(db, user, "phi_view" if revealed else "ai_task_view", "ai_task", task.id, request=request)
    out = _serialize(db, task, user, reveal, detail=True)
    out.evaluations = [EvaluationOut.model_validate(e) for e in
                       db.query(Evaluation).filter(Evaluation.task_id == task.id).order_by(Evaluation.id).all()]
    return out


@router.post("/reviews/{task_id}/decision", response_model=TaskOut)
def review_decision(task_id: int, body: ReviewDecision, background: BackgroundTasks, db: Session = Depends(get_db),
                    user: User = Depends(require(Permission.REVIEW_DECIDE))):
    task = _get_task(db, user, task_id)
    task = decide(db, task, user, body.action, body.modified_output, body.comment)
    if task.status == TaskStatus.APPROVED:
        # Re-score with the human-approved output as ground truth (context recall, answer correctness).
        background.add_task(evaluate_task_by_id, task.id, "review")
    return _serialize(db, task, user, reveal=True)
