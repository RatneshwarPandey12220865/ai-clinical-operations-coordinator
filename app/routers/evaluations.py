"""RAG quality evaluation (RAGAS-style metrics) endpoints."""
import json
from collections import defaultdict

from fastapi import APIRouter, Depends, Request
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session

from app.audit import log_event
from app.database import get_db
from app.evaluation.ragas_metrics import to_ragas_record
from app.evaluation.service import evaluate_task, sample_from_task
from app.models import AITask, Evaluation, TaskStatus, TaskType, User
from app.rbac import GLOBAL_SCOPE_ROLES, Permission, require
from app.schemas import EvaluationOut, EvaluationRun

router = APIRouter(prefix="/api/evaluations", tags=["quality evaluation"])
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness")


def _scoped_tasks(db: Session, user: User):
    q = db.query(AITask).filter(AITask.ai_output.isnot(None))
    if user.role not in GLOBAL_SCOPE_ROLES:
        q = q.filter(AITask.department_id == user.department_id)
    return q


@router.get("/summary")
def summary(db: Session = Depends(get_db), user: User = Depends(require(Permission.METRICS_READ))):
    """Mean score per task type and stage, using each task's latest evaluation per stage."""
    task_ids = {t.id: t.task_type.value for t in _scoped_tasks(db, user).all()}
    latest: dict[tuple[int, str], Evaluation] = {}
    for e in db.query(Evaluation).filter(Evaluation.task_id.in_(task_ids)).order_by(Evaluation.id).all():
        latest[(e.task_id, e.stage)] = e
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (task_id, stage), e in latest.items():
        for m in METRICS:
            value = getattr(e, m)
            if value is not None:
                buckets[f"{task_ids[task_id]}|{stage}"][m].append(value)
    out = []
    for task_type in TaskType:
        for stage in ("generation", "review"):
            b = buckets.get(f"{task_type.value}|{stage}", {})
            n = sum(1 for (tid, st) in latest if st == stage and task_ids[tid] == task_type.value)
            out.append({"task_type": task_type.value, "stage": stage, "evaluated_tasks": n,
                        **{m: round(sum(v) / len(v), 3) if (v := b.get(m)) else None for m in METRICS}})
    return out


@router.get("", response_model=list[EvaluationOut])
def list_evaluations(task_id: int | None = None, limit: int = 100, db: Session = Depends(get_db),
                     user: User = Depends(require(Permission.METRICS_READ))):
    ids = [t.id for t in _scoped_tasks(db, user).all()]
    q = db.query(Evaluation).filter(Evaluation.task_id.in_(ids))
    if task_id is not None:
        q = q.filter(Evaluation.task_id == task_id)
    return q.order_by(Evaluation.id.desc()).limit(min(limit, 1000)).all()


@router.post("/run", response_model=list[EvaluationOut])
def run(body: EvaluationRun, request: Request, db: Session = Depends(get_db),
        user: User = Depends(require(Permission.EVAL_RUN))):
    """(Re)score tasks, e.g. after changing prompts or the judge. Approved tasks are scored against
    their human-approved output; others at generation stage."""
    q = _scoped_tasks(db, user)
    if body.task_ids:
        q = q.filter(AITask.id.in_(body.task_ids))
    results = []
    for task in q.order_by(AITask.id).limit(500).all():
        stage = "review" if task.status == TaskStatus.APPROVED else "generation"
        if (e := evaluate_task(db, task, stage, body.mode)) is not None:
            results.append(e)
    log_event(db, user, "evaluation_run", "ai_task", None,
              {"tasks": len(results), "mode": body.mode or "default"}, request=request)
    return results


@router.get("/dataset", response_class=PlainTextResponse)
def dataset(request: Request, approved_only: bool = True, db: Session = Depends(get_db),
            user: User = Depends(require(Permission.EVAL_RUN))):
    """De-identified JSONL (question / answer / contexts / ground_truth) for offline evaluation with
    the `ragas` library or any other harness. The human-approved output is the ground truth."""
    q = _scoped_tasks(db, user)
    if approved_only:
        q = q.filter(AITask.status == TaskStatus.APPROVED)
    rows = []
    for task in q.order_by(AITask.id).all():
        record = to_ragas_record(sample_from_task(task, "review"))
        rows.append(json.dumps({"task_id": task.id, "task_type": task.task_type.value, **record}, ensure_ascii=False))
    log_event(db, user, "evaluation_dataset_export", "ai_task", None, {"rows": len(rows)}, request=request)
    return PlainTextResponse("\n".join(rows), media_type="application/x-ndjson")
