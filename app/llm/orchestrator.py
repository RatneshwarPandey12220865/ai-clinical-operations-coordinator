"""LLM orchestration: prompt construction, schema enforcement, guardrails."""
import json
import re

from pydantic import BaseModel, ValidationError

from app.config import get_settings
from app.llm.providers import LLMProvider, LLMRequest
from app.llm.schemas import SCHEMAS
from app.models import TaskType

SYSTEM_PROMPT = """You are an administrative assistant for a hospital operations team.
You are NOT a clinician. Hard rules:
- Never provide diagnoses, differential diagnoses, prognoses, treatment or medication advice.
- Only restate facts present in the provided context; if something is not stated, say it is not documented.
- Identifiers have been replaced with placeholders such as [PATIENT_NAME] or [DATE_D3_1].
  Keep placeholders exactly as written. Never guess or invent real identifiers.
- Cite source chunks using their reference, e.g. [doc:3#0].
- Your output is a DRAFT that a human will review before any use.
Return output that conforms exactly to the requested JSON schema."""

TASK_INSTRUCTIONS = {
    TaskType.SUMMARY: "Produce an administrative summary of the patient's documentation for care-coordination staff.",
    TaskType.MISSING_INFO: ("Review the operational findings and documents and report every missing or incomplete "
                            "administrative item that could block the upcoming appointment."),
    TaskType.ADMIN_NOTE: "Draft a concise administrative note to the appropriate team about outstanding items.",
}

RETRIEVAL_QUERIES = {
    TaskType.SUMMARY: "history summary plan follow-up visit referral assessment medications allergies",
    TaskType.MISSING_INFO: "pre-authorization prior authorization lab results referral insurance consent form pending",
    TaskType.ADMIN_NOTE: "pending outstanding follow-up scheduling authorization referral",
}

_DIAGNOSTIC_RE = re.compile(
    r"\b(diagnos(?:is|ed|e|es)\s+(?:of|with|is)|differential|prognosis|prescrib\w*|"
    r"recommend(?:ed|s)?\s+(?:starting|stopping|increasing|decreasing|treatment|therapy|medication)|"
    r"(?:increase|decrease|adjust)\s+the\s+dose|likely\s+(?:has|suffers))\b", re.I)
_TOKEN_RE = re.compile(r"\[[A-Z][A-Z0-9_]*\]")


def render_prompt(task_type: TaskType, context: dict) -> str:
    parts = [f"TASK: {TASK_INSTRUCTIONS[task_type]}"]
    if context.get("instructions"):
        parts.append(f"REQUESTER NOTES (masked): {context['instructions']}")
    if context.get("patient"):
        parts.append("PATIENT CONTEXT:\n" + json.dumps(context["patient"], indent=2))
    if context.get("appointment"):
        parts.append("APPOINTMENT:\n" + json.dumps(context["appointment"], indent=2))
    if context.get("findings"):
        parts.append("OPERATIONAL RULE FINDINGS:\n" + json.dumps(
            [{k: f[k] for k in ("code", "severity", "message", "suggested_action", "owner_role")}
             for f in context["findings"]], indent=2))
    chunks = context.get("chunks") or []
    parts.append("DOCUMENT EXCERPTS:\n" + ("\n\n".join(f"[{c['ref']}]\n{c['text']}" for c in chunks)
                                           if chunks else "(none available)"))
    return "\n\n".join(parts)


def _flatten(value) -> str:
    if isinstance(value, dict):
        return " ".join(_flatten(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(_flatten(v) for v in value)
    return str(value)


def guardrail_check(output: dict, known_tokens: set[str]) -> list[str]:
    """Post-generation checks. Flags are surfaced to the human reviewer, not silently fixed."""
    text = _flatten(output)
    flags = []
    if m := _DIAGNOSTIC_RE.search(text):
        flags.append(f"diagnostic_language: '{m.group(0)}'")
    unknown = {t for t in _TOKEN_RE.findall(text) if t not in known_tokens}
    if unknown:
        flags.append(f"unknown_placeholders: {sorted(unknown)}")
    return flags


class StructuredOutputError(RuntimeError):
    pass


def generate_structured(provider: LLMProvider, task_type: TaskType, context: dict) -> tuple[BaseModel, str]:
    """Call the provider until its output validates against the task schema."""
    schema = SCHEMAS[task_type]
    request = LLMRequest(task_type=task_type, system=SYSTEM_PROMPT,
                         prompt=render_prompt(task_type, context), schema=schema, context=context)
    feedback = None
    for _ in range(get_settings().llm_max_retries + 1):
        raw = provider.generate(request, feedback)
        try:
            return schema.model_validate_json(raw), request.prompt
        except ValidationError as exc:
            feedback = exc.json(include_url=False)[:2000]
    raise StructuredOutputError(f"Output failed schema validation after retries: {feedback}")
