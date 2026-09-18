"""Builds evaluation samples from stored AI tasks and persists quality scores."""
import logging
import re
from functools import lru_cache

from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import SessionLocal
from app.evaluation.ragas_metrics import EvalSample, HeuristicJudge, LLMJudge, NLIJudge, evaluate_sample
from app.llm.orchestrator import TASK_INSTRUCTIONS
from app.llm.providers import get_provider
from app.models import AITask, Evaluation, TaskStatus

log = logging.getLogger(__name__)
_CHUNK_HEADER = re.compile(r"^\[doc:\d+#\d+\]\n", re.M)
_JSON_NOISE = re.compile(r'[{}\[\],"]|^\s*"?\w+"?:\s*', re.M)


def sample_from_task(task: AITask, stage: str) -> EvalSample:
    """Reconstruct exactly what the model saw from the stored (masked) prompt."""
    prompt = task.prompt_masked or ""
    header, _, documents = prompt.partition("DOCUMENT EXCERPTS:\n")
    question = TASK_INSTRUCTIONS[task.task_type]
    notes = re.search(r"^REQUESTER NOTES \(masked\): (.+)$", header, re.M)
    if notes:
        question += " " + notes.group(1)

    contexts = []
    for line in header.splitlines():
        if line.startswith(("TASK:", "REQUESTER NOTES")):
            continue
        cleaned = _JSON_NOISE.sub(" ", line).strip()
        if len(cleaned) > 3:
            contexts.append(cleaned)
    retrieved = [c.strip() for c in _CHUNK_HEADER.split(documents) if c.strip() and c.strip() != "(none available)"]
    reference = task.final_output if stage == "review" and task.status == TaskStatus.APPROVED else None
    return EvalSample(task_type=task.task_type, question=question, answer=task.ai_output or {},
                      contexts=contexts + retrieved, retrieved=retrieved, reference=reference)


@lru_cache
def get_nli_judge() -> NLIJudge | None:
    s = get_settings()
    try:
        return NLIJudge(s.nli_model, s.nli_entailment_threshold, s.hf_cache_dir or None)
    except Exception as exc:  # noqa: BLE001 - library missing, no network, bad model id
        log.warning("NLI judge %s unavailable (%s); using the heuristic judge", s.nli_model, exc)
        return None


def _judge(mode: str | None):
    mode = mode or get_settings().eval_mode
    if mode == "nli":
        return get_nli_judge() or HeuristicJudge()
    if mode == "llm":
        provider = get_provider()
        if provider.name != "mock":
            return LLMJudge(provider)
        log.info("eval_mode=llm but LLM_PROVIDER=mock; falling back to the heuristic judge")
    return HeuristicJudge()


def evaluate_task(db: Session, task: AITask, stage: str, mode: str | None = None) -> Evaluation | None:
    if not task.ai_output:
        return None
    judge = _judge(mode)
    try:
        result = evaluate_sample(sample_from_task(task, stage), judge)
    except Exception:  # noqa: BLE001 - an LLM judge failure degrades to the offline judge
        if isinstance(judge, HeuristicJudge):
            raise
        log.exception("LLM judge failed for task %s; using heuristic judge", task.id)
        result = evaluate_sample(sample_from_task(task, stage), HeuristicJudge())
    evaluation = Evaluation(task_id=task.id, stage=stage, evaluator=result.details["judge"],
                            faithfulness=result.faithfulness, answer_relevancy=result.answer_relevancy,
                            context_precision=result.context_precision, context_recall=result.context_recall,
                            answer_correctness=result.answer_correctness, details=result.details)
    db.add(evaluation)
    db.commit()
    return evaluation


def evaluate_task_by_id(task_id: int, stage: str) -> None:
    """Background-safe entry point: never raises into the caller's workflow."""
    with SessionLocal() as db:
        try:
            task = db.get(AITask, task_id)
            if task:
                evaluate_task(db, task, stage)
        except Exception:  # noqa: BLE001
            log.exception("Evaluation failed for task %s", task_id)
