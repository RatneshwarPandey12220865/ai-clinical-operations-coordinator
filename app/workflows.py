"""AI task workflow: request -> mask -> retrieve -> generate -> PENDING_REVIEW -> human decision."""
import difflib
import json
import logging

from fastapi import BackgroundTasks, HTTPException
from sqlalchemy.orm import Session

from app.audit import log_event
from app.config import get_settings
from app.database import SessionLocal
from app.evaluation.service import evaluate_task_by_id
from app.llm.orchestrator import RETRIEVAL_QUERIES, generate_structured, guardrail_check
from app.llm.providers import get_provider
from app.llm.schemas import SCHEMAS
from app.models import AITask, Appointment, Document, Patient, TaskStatus, TaskType, User, utcnow
from app.phi import PHIMasker, contains_known_phi
from app.rag.store import LocalVectorStore
from app.rules import evaluate_appointment, find_bottlenecks, relative_time

log = logging.getLogger(__name__)


def create_task(db: Session, user: User, task_type: TaskType, patient: Patient,
                appointment: Appointment | None, instructions: str | None,
                background: BackgroundTasks | None = None) -> AITask:
    task = AITask(task_type=task_type, status=TaskStatus.QUEUED, patient_id=patient.id,
                  appointment_id=appointment.id if appointment else None,
                  department_id=patient.department_id, requested_by=user.id, instructions=instructions)
    db.add(task)
    db.commit()
    log_event(db, user, "ai_task_requested", "ai_task", task.id,
              {"task_type": task_type.value, "patient_id": patient.id,
               "appointment_id": task.appointment_id})
    dispatch(task.id, background)
    return task


def dispatch(task_id: int, background: BackgroundTasks | None) -> None:
    """Run inline or after the response. Swap for Celery/RQ `.delay()` to scale out."""
    if background is not None and get_settings().task_execution == "background":
        background.add_task(run_task, task_id)
    else:
        run_task(task_id)


def _build_context(db: Session, task: AITask, patient: Patient, masker: PHIMasker) -> dict:
    settings = get_settings()
    appt = db.get(Appointment, task.appointment_id) if task.appointment_id else None
    has_docs = db.query(Document).filter(Document.patient_id == patient.id).first() is not None

    if appt:
        findings = [f.to_dict() for f in evaluate_appointment(appt, patient, has_docs)]
    else:
        findings = [f.to_dict() for f in find_bottlenecks(db, [patient.department_id],
                                                           settings.bottleneck_window_days, patient.id)]

    query = f"{task.instructions or ''} {RETRIEVAL_QUERIES[task.task_type]}"
    chunks = LocalVectorStore(db).search(query, patient.department_id, patient.id, settings.rag_top_k)

    # Re-mask retrieved text with the patient masker as a second line of defence.
    context = {
        "patient": {
            "name": "[PATIENT_NAME]",
            "department": patient.department.name,
            "insurance_on_file": bool(patient.insurance_provider and patient.insurance_member_id),
        },
        "findings": findings,
        "chunks": [{"ref": c.ref, "chunk_id": c.chunk_id, "text": masker.mask(c.text)} for c in chunks],
        "instructions": masker.mask(task.instructions) if task.instructions else None,
    }
    if appt:
        context["appointment"] = {
            "type": appt.appointment_type,
            "relative_time": relative_time(appt.scheduled_at),
            "preauth_status": appt.preauth_status,
            "required_labs": appt.required_labs, "completed_labs": appt.completed_labs,
            "required_forms": appt.required_forms, "completed_forms": appt.completed_forms,
        }
    return context


def run_task(task_id: int) -> None:
    db = SessionLocal()
    try:
        task = db.get(AITask, task_id)
        if not task or task.status != TaskStatus.QUEUED:
            return
        task.status = TaskStatus.RUNNING
        db.commit()
        patient = db.get(Patient, task.patient_id)
        provider = get_provider()
        try:
            masker = PHIMasker.for_patient(patient)
            context = _build_context(db, task, patient, masker)

            # Merge token maps from the source documents so outputs can be re-identified.
            phi_map = dict(masker.mapping)
            doc_ids = {int(c["ref"].split(":")[1].split("#")[0]) for c in context["chunks"]}
            for doc in db.query(Document).filter(Document.id.in_(doc_ids)).all() if doc_ids else []:
                phi_map.update(doc.phi_map or {})

            # Hard stop: nothing leaves the process if a direct identifier survived masking.
            probe = json.dumps(context)
            if leaks := contains_known_phi(probe, patient):
                raise RuntimeError(f"PHI leak blocked before LLM call: {leaks}")

            output, prompt = generate_structured(provider, task.task_type, context)
            output_dict = output.model_dump()
            task.llm_provider = provider.name
            task.prompt_masked = prompt
            task.retrieved_chunk_ids = [c["chunk_id"] for c in context["chunks"]]
            task.phi_map = phi_map
            task.ai_output = output_dict
            task.guardrail_flags = guardrail_check(output_dict, set(phi_map))
            if leaks := contains_known_phi(json.dumps(output_dict), patient):
                task.guardrail_flags = task.guardrail_flags + [f"phi_in_output: {leaks}"]
            task.status = TaskStatus.PENDING_REVIEW
            task.completed_at = utcnow()
            db.commit()
            log_event(db, None, "ai_task_completed", "ai_task", task.id, {
                "provider": provider.name, "retrieved_chunk_ids": task.retrieved_chunk_ids,
                "guardrail_flags": task.guardrail_flags, "status": task.status.value,
            }, username="system")
            if get_settings().eval_on_generation:
                evaluate_task_by_id(task.id, "generation")
        except Exception as exc:  # noqa: BLE001
            log.exception("AI task %s failed", task_id)
            db.rollback()
            task = db.get(AITask, task_id)
            task.status = TaskStatus.FAILED
            task.error = str(exc)[:2000]
            task.completed_at = utcnow()
            db.commit()
            log_event(db, None, "ai_task_failed", "ai_task", task.id,
                      {"provider": provider.name, "error": str(exc)[:500]}, outcome="failure", username="system")
    finally:
        db.close()


def mask_values(value, masker: PHIMasker):
    """Mask every string inside a JSON-like structure (keys and enum-like values are left intact)."""
    if isinstance(value, str):
        return masker.mask(value)
    if isinstance(value, list):
        return [mask_values(v, masker) for v in value]
    if isinstance(value, dict):
        return {k: mask_values(v, masker) for k, v in value.items()}
    return value


def similarity(a: dict, b: dict) -> float:
    return round(difflib.SequenceMatcher(None, json.dumps(a, sort_keys=True),
                                         json.dumps(b, sort_keys=True)).ratio(), 4)


def decide(db: Session, task: AITask, reviewer: User, action: str,
           modified_output: dict | None, comment: str | None) -> AITask:
    if task.status != TaskStatus.PENDING_REVIEW:
        raise HTTPException(409, f"Task is {task.status.value}, not PENDING_REVIEW")
    if task.requested_by == reviewer.id and not get_settings().allow_self_approval:
        raise HTTPException(403, "Separation of duties: you cannot review a task you requested")

    if action == "reject":
        if not comment:
            raise HTTPException(422, "A comment is required when rejecting")
        task.status = TaskStatus.REJECTED
    elif action in ("approve", "modify"):
        final = task.ai_output
        if action == "modify":
            if modified_output is None:
                raise HTTPException(422, "modified_output is required for 'modify'")
            # Reviewers edit the re-identified text; re-mask before storing so the
            # stored output stays de-identified and comparable with the AI draft.
            # New tokens get a per-task review namespace so they cannot collide with tokens
            # already in the task's map, and are persisted so they can be re-identified later.
            patient = db.get(Patient, task.patient_id)
            masker = PHIMasker.for_patient(patient, namespace=f"R{task.id}")
            for token, value in (task.phi_map or {}).items():
                if token not in masker.mapping:
                    masker.add_known(token.strip("[]"), value)
            remasked = mask_values(modified_output, masker)
            try:
                final = SCHEMAS[task.task_type].model_validate(remasked).model_dump()
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(422, f"modified_output does not match schema: {exc}") from exc
            task.phi_map = {**(task.phi_map or {}), **masker.mapping}
        task.final_output = final
        task.edit_similarity = similarity(task.ai_output, final)
        task.was_modified = task.edit_similarity < 1.0
        task.status = TaskStatus.APPROVED
    else:
        raise HTTPException(422, "action must be approve | modify | reject")

    task.reviewer_id = reviewer.id
    task.review_comment = comment
    task.reviewed_at = utcnow()
    db.commit()
    log_event(db, reviewer, f"review_{action}", "ai_task", task.id, {
        "task_type": task.task_type.value, "final_status": task.status.value,
        "was_modified": task.was_modified, "edit_similarity": task.edit_similarity,
    })
    return task
