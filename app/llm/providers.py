"""LLM provider adapters.

  mock      - deterministic, offline, no data leaves the process (default; used by tests)
  anthropic - Claude via the Messages API; structured output enforced with a forced tool call
  ollama    - self-hosted model (Llama 3, Mistral, ...); JSON-schema constrained decoding
  huggingface - Hugging Face Inference API/Endpoints or self-hosted TGI; JSON-schema response_format

All providers receive only PHI-masked prompts (see orchestrator).
"""
import json
import re
from dataclasses import dataclass, field

from pydantic import BaseModel

from app.config import get_settings
from app.models import TaskType


@dataclass
class LLMRequest:
    task_type: TaskType | None  # None for non-task calls such as evaluation judging
    system: str
    prompt: str
    schema: type[BaseModel]
    # Structured, already-masked context. Real providers see it via `prompt`;
    # the mock provider reads it directly to build deterministic output.
    context: dict = field(default_factory=dict)


class LLMProvider:
    name = "base"
    is_external = True  # does data leave the internal network?

    def generate(self, request: LLMRequest, feedback: str | None = None) -> str:
        """Return a JSON string that should validate against request.schema."""
        raise NotImplementedError


class AnthropicProvider(LLMProvider):
    name = "anthropic"
    is_external = True

    def __init__(self) -> None:
        import anthropic

        settings = get_settings()
        if not settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.anthropic_model

    def generate(self, request: LLMRequest, feedback: str | None = None) -> str:
        content = request.prompt
        if feedback:
            content += f"\n\nYour previous output was invalid: {feedback}\nReturn corrected output."
        response = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=request.system,
            messages=[{"role": "user", "content": content}],
            tools=[{
                "name": "submit_output",
                "description": f"Submit the {request.task_type.value if request.task_type else 'evaluation'} result.",
                "input_schema": request.schema.model_json_schema(),
            }],
            tool_choice={"type": "tool", "name": "submit_output"},
        )
        for block in response.content:
            if block.type == "tool_use":
                return json.dumps(block.input)
        raise RuntimeError("Model did not return structured output")


class OllamaProvider(LLMProvider):
    name = "ollama"
    is_external = False  # runs inside the network

    def __init__(self) -> None:
        import ollama

        settings = get_settings()
        self.client = ollama.Client(host=settings.ollama_host)
        self.model = settings.ollama_model

    def generate(self, request: LLMRequest, feedback: str | None = None) -> str:
        messages = [{"role": "system", "content": request.system},
                    {"role": "user", "content": request.prompt}]
        if feedback:
            messages.append({"role": "user", "content": f"Previous output was invalid: {feedback}. Try again."})
        response = self.client.chat(model=self.model, messages=messages,
                                    format=request.schema.model_json_schema(),
                                    options={"temperature": 0})
        return response.message.content


class HuggingFaceProvider(LLMProvider):
    """Hugging Face `InferenceClient`: serverless Inference Providers / Inference Endpoints, or a
    self-hosted Text Generation Inference (TGI) server when HF_BASE_URL is set.

    Structured output is enforced server-side with a JSON-schema `response_format`
    (grammar-constrained decoding on TGI) and validated again by the orchestrator.
    """

    name = "huggingface"

    def __init__(self, client=None) -> None:
        settings = get_settings()
        self.model = settings.hf_model
        # A self-hosted TGI endpoint keeps data inside the network; the hosted API does not.
        self.is_external = not settings.hf_base_url
        if client is None:
            from huggingface_hub import InferenceClient

            client = (InferenceClient(base_url=settings.hf_base_url, token=settings.hf_token or None, timeout=120)
                      if settings.hf_base_url else
                      InferenceClient(model=settings.hf_model, token=settings.hf_token or None, timeout=120))
        self.client = client

    def generate(self, request: LLMRequest, feedback: str | None = None) -> str:
        messages = [{"role": "system", "content": request.system},
                    {"role": "user", "content": request.prompt}]
        if feedback:
            messages.append({"role": "user", "content": f"Previous output was invalid: {feedback}. Return corrected JSON."})
        response = self.client.chat_completion(
            messages=messages, max_tokens=2048, temperature=0.01, seed=0,
            response_format={"type": "json_schema", "json_schema": {
                "name": request.schema.__name__, "schema": request.schema.model_json_schema(), "strict": True}},
        )
        content = response.choices[0].message.content or ""
        return re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())  # tolerate fenced output


class MockProvider(LLMProvider):
    """Rule-based stand-in so the whole workflow runs offline and deterministically."""

    name = "mock"
    is_external = False

    _PENDING_RE = re.compile(r"\b(pending|awaiting|outstanding|follow[- ]?up|required|needs?|not yet|scheduled)\b", re.I)

    def generate(self, request: LLMRequest, feedback: str | None = None) -> str:
        if request.task_type is None:
            raise NotImplementedError("The mock provider cannot act as an evaluation judge")
        builder = {
            TaskType.SUMMARY: self._summary,
            TaskType.MISSING_INFO: self._missing_info,
            TaskType.ADMIN_NOTE: self._admin_note,
        }[request.task_type]
        return json.dumps(builder(request.context))

    _SPLIT_RE = re.compile(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<=[.!?])\s+|\n+")
    _TOKEN_RE = re.compile(r"\[[A-Z0-9_]+\]")

    @classmethod
    def _sentences(cls, text: str) -> list[str]:
        out = []
        for s in (s.strip() for s in cls._SPLIT_RE.split(text.split(" ... ", 1)[-1])):
            letters = cls._TOKEN_RE.sub("", s)
            if len(s) < 25 or s.isupper() or len(re.findall(r"[a-z]{3,}", letters)) < 4:
                continue  # headers and identifier-only lines carry no content
            out.append(s)
        return out

    def _summary(self, ctx: dict) -> dict:
        chunks = ctx.get("chunks", [])
        if not chunks:
            return {"summary": "No indexed documents are available for this patient.",
                    "key_points": [], "pending_items": [], "sources": []}
        key_points, pending, lead = [], [], []
        for chunk in chunks:
            sentences = self._sentences(chunk["text"])
            if sentences:
                lead.append(sentences[0])
            for s in sentences[:4]:
                key_points.append(f"{s} [{chunk['ref']}]")
            pending += [f"{s} [{chunk['ref']}]" for s in sentences if self._PENDING_RE.search(s)]
        return {
            "summary": " ".join(lead[:4]),
            "key_points": key_points[:8],
            "pending_items": list(dict.fromkeys(pending))[:6],
            "sources": [c["ref"] for c in chunks],
        }

    def _missing_info(self, ctx: dict) -> dict:
        items = [{
            "field": f["code"].lower() if not f.get("field") else f["field"],
            "description": f["message"],
            "severity": f["severity"],
            "suggested_action": f.get("suggested_action", "Follow up and update the record."),
            "owner_role": f.get("owner_role", "coordinator"),
        } for f in ctx.get("findings", [])]
        blocking = [i for i in items if i["severity"] == "high"]
        return {
            "items": items,
            "ready_for_appointment": not blocking,
            "rationale": (f"{len(blocking)} blocking item(s) must be resolved before the visit."
                          if blocking else
                          "No blocking administrative gaps detected." if not items else
                          "Only non-blocking items outstanding."),
        }

    def _admin_note(self, ctx: dict) -> dict:
        appt = ctx.get("appointment") or {}
        findings = ctx.get("findings", [])
        actions = [f.get("suggested_action", f["message"]) for f in findings]
        when = appt.get("relative_time", "an upcoming date")
        lines = [f"Regarding [PATIENT_NAME]'s {appt.get('type', 'upcoming')} appointment ({when}).", ""]
        if findings:
            lines.append("The following administrative items are outstanding:")
            lines += [f"- {f['message']}" for f in findings]
        else:
            lines.append("All administrative prerequisites appear to be complete.")
        if ctx.get("instructions"):
            lines += ["", f"Additional context: {ctx['instructions']}"]
        lines += ["", "Please action the items above and update the scheduling record."]
        return {
            "subject": f"Pre-visit admin follow-up: {appt.get('type', 'appointment')}",
            "body": "\n".join(lines),
            "recipient_role": "coordinator",
            "action_items": actions,
        }


def get_provider(name: str | None = None) -> LLMProvider:
    name = (name or get_settings().llm_provider).lower()
    if name == "anthropic":
        return AnthropicProvider()
    if name == "ollama":
        return OllamaProvider()
    if name == "huggingface":
        return HuggingFaceProvider()
    return MockProvider()
