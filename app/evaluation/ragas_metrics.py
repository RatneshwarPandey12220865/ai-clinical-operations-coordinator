"""RAGAS-style quality metrics for RAG outputs, computed on de-identified data only.

Metric definitions follow RAGAS (Es et al., 2023, "RAGAS: Automated Evaluation of Retrieval Augmented
Generation"):

  faithfulness        supported answer claims / all answer claims               (grounding in what the model saw)
  answer_relevancy    answer claims that address the question / all answer claims   (on-task-ness)
  context_precision   rank-weighted precision of retrieved chunks              (retrieval ranking quality)
  context_recall      reference claims supported by the context / all reference claims
  answer_correctness  0.75 * claim-level F1(answer vs reference) + 0.25 * semantic similarity

The *reference* (RAGAS "ground truth") is the human-approved final output from the HITL queue, so
context_recall and answer_correctness become available once a reviewer approves a task.

Judges:
  NLIJudge        Hugging Face NLI cross-encoder decides whether context entails each claim (default)
  HeuristicJudge  offline, deterministic, lexical claim support (fallback; no model needed)
  LLMJudge        asks the configured LLM provider for per-claim / per-chunk verdicts (RAGAS' own method)
All judges run locally except LLMJudge with an external provider; inputs are always de-identified.
"""
import json
import re
from dataclasses import dataclass, field

from pydantic import BaseModel

from app.llm.providers import LLMProvider, LLMRequest
from app.models import TaskType
from app.rag.embeddings import cosine, embed

_STOP = frozenset(
    "a an and are as at be been by for from has have in is it its of on or that the to was were will with this "
    "these those there their they them not no yet any all per please before after into than then also can may "
    "should would could must".split()
)
_WORD_RE = re.compile(r"\[[A-Za-z0-9_]+\]|[a-z0-9][a-z0-9'-]*")
_REF_RE = re.compile(r"\[doc:\d+#\d+\]")
_SENT_RE = re.compile(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<=[.!?])\s+|\n+")

# Offline relevance proxy: vocabulary a relevant answer for each task is expected to draw on.
TASK_LEXICON = {
    TaskType.SUMMARY: "admitted discharged history documented follow-up scheduled pending outstanding plan referral "
                      "medications results procedure visit consent reviewed completed requested evaluation cycle "
                      "infusion imaging report reconciled condition",
    TaskType.MISSING_INFO: "missing incomplete required pre-authorization authorization lab result form referral "
                           "insurance contact document consent pending submitted denied approved blocking",
    TaskType.ADMIN_NOTE: "outstanding pending action follow-up appointment authorization pre-authorization lab result "
                         "form referral insurance consent schedule scheduling update confirm submit request",
}
SUPPORT_THRESHOLD = 0.6  # share of a claim's content words that must appear in one context unit
MATCH_THRESHOLD = 0.6  # overlap needed for two claims to count as the same statement


# ---------- text utilities ----------
def content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(_REF_RE.sub(" ", text.lower())) if w not in _STOP and len(w) > 2}


def _sentences(text: str) -> list[str]:
    out = []
    for s in _SENT_RE.split(text or ""):
        s = s.strip(" -•\t")
        if not s or s.endswith(":") or s.lower().startswith(("please ", "regarding ")):
            continue  # headings, calls-to-action and salutations are not factual claims
        if len(content_words(s)) >= 3:
            out.append(s)
    return out


def extract_claims(task_type: TaskType, output: dict | None) -> list[str]:
    """Break a structured output into atomic, checkable statements."""
    if not output:
        return []
    if task_type == TaskType.SUMMARY:
        claims = _sentences(output.get("summary", ""))
        claims += [c for item in output.get("key_points", []) + output.get("pending_items", []) for c in _sentences(item)]
    elif task_type == TaskType.MISSING_INFO:
        claims = [c for i in output.get("items", []) for c in _sentences(i.get("description", ""))]
    else:
        claims = _sentences(output.get("body", "")) + [c for a in output.get("action_items", []) for c in _sentences(a)]
    return list(dict.fromkeys(claims))


def _overlap(claim: str, unit: str) -> float:
    cw = content_words(claim)
    return len(cw & content_words(unit)) / len(cw) if cw else 0.0


def _flatten(value) -> str:
    if isinstance(value, dict):
        return " ".join(_flatten(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(_flatten(v) for v in value)
    return str(value)


# ---------- inputs ----------
@dataclass
class EvalSample:
    task_type: TaskType
    question: str
    answer: dict
    contexts: list[str]  # everything the model was grounded on (findings, appointment, chunks)
    retrieved: list[str]  # retrieved chunks only, in rank order (for context precision)
    reference: dict | None = None  # human-approved output


@dataclass
class EvalResult:
    faithfulness: float | None
    answer_relevancy: float | None
    context_precision: float | None
    context_recall: float | None
    answer_correctness: float | None
    details: dict = field(default_factory=dict)


# ---------- judges ----------
class HeuristicJudge:
    name = "heuristic"

    def claim_support(self, claims: list[str], contexts: list[str]) -> list[bool]:
        return [max((_overlap(c, ctx) for ctx in contexts), default=0.0) >= SUPPORT_THRESHOLD for c in claims]

    def chunk_relevance(self, chunks: list[str], claims: list[str]) -> list[bool]:
        return [any(_overlap(c, chunk) >= SUPPORT_THRESHOLD for c in claims) for chunk in chunks]

    def claim_relevance(self, claims: list[str], question: str, task_type: TaskType) -> list[bool]:
        vocab = content_words(question + " " + TASK_LEXICON[task_type])
        stems = {w[:6] for w in vocab}
        return [any(w in vocab or w[:6] in stems for w in content_words(c)) for c in claims]


class NLIJudge:
    """Hugging Face NLI cross-encoder: a claim is supported when some context unit entails it.

    Semantic rather than lexical, so paraphrases count as support and topical-but-unsupported
    statements do not. Answer relevancy still uses the lexical proxy (NLI does not measure on-topic-ness).
    """

    def __init__(self, model_name: str, threshold: float = 0.5, cache_dir: str | None = None) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, cache_folder=cache_dir, device="cpu")
        labels = {str(v).lower(): int(k) for k, v in self.model.model.config.id2label.items()}
        if "entailment" not in labels:
            raise ValueError(f"{model_name} has no 'entailment' label: {labels}")
        self.entailment_index = labels["entailment"]
        self.threshold = threshold
        self.name = f"nli:{model_name.split('/')[-1]}"
        self._lexical = HeuristicJudge()

    def _entailment(self, premises: list[str], hypotheses: list[str]) -> list[list[float]]:
        """Matrix [hypothesis][premise] of entailment probabilities."""
        if not premises or not hypotheses:
            return [[] for _ in hypotheses]
        pairs = [(p, h) for h in hypotheses for p in premises]
        probs = self.model.predict(pairs, apply_softmax=True, batch_size=32, show_progress_bar=False)
        flat = [float(row[self.entailment_index]) for row in probs]
        n = len(premises)
        return [flat[i * n:(i + 1) * n] for i in range(len(hypotheses))]

    @staticmethod
    def _premises(context: str) -> list[str]:
        """Sentence windows (1 and 2 sentences). Small NLI models lose entailment signal over long
        premises, so claims are checked against sentence-level windows (as in SummaC)."""
        sents = [s.strip() for s in _SENT_RE.split(context) if len(s.strip()) > 3]
        return list(dict.fromkeys(sents + [f"{a} {b}" for a, b in zip(sents, sents[1:])])) or [context]

    def claim_support(self, claims: list[str], contexts: list[str]) -> list[bool]:
        premises = list(dict.fromkeys(p for ctx in contexts for p in self._premises(ctx)))
        return [max(row, default=0.0) >= self.threshold for row in self._entailment(premises, claims)]

    def chunk_relevance(self, chunks: list[str], claims: list[str]) -> list[bool]:
        relevant = []
        for chunk in chunks:
            matrix = self._entailment(self._premises(chunk), claims)
            relevant.append(any(p >= self.threshold for row in matrix for p in row))
        return relevant

    def claim_relevance(self, claims: list[str], question: str, task_type: TaskType) -> list[bool]:
        return self._lexical.claim_relevance(claims, question, task_type)


class _Verdict(BaseModel):
    index: int
    supported: bool
    reason: str = ""


class _Verdicts(BaseModel):
    verdicts: list[_Verdict]


JUDGE_SYSTEM = """You are an evaluation judge for a hospital administrative assistant.
Judge each numbered item strictly as instructed, using only the provided context. Placeholders such as
[PATIENT_NAME] are de-identification tokens: treat identical placeholders as the same entity.
Return one verdict per numbered item, in order."""


class LLMJudge:
    """RAGAS' LLM-as-judge verification using the configured provider (masked data only)."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider
        self.name = f"llm:{provider.name}"

    def _ask(self, instruction: str, items: list[str], context: str) -> list[bool]:
        if not items:
            return []
        numbered = "\n".join(f"{i}. {x}" for i, x in enumerate(items))
        prompt = f"{instruction}\n\nCONTEXT:\n{context}\n\nITEMS:\n{numbered}"
        raw = self.provider.generate(LLMRequest(task_type=None, system=JUDGE_SYSTEM, prompt=prompt, schema=_Verdicts))
        verdicts = {v.index: v.supported for v in _Verdicts.model_validate_json(raw).verdicts}
        return [verdicts.get(i, False) for i in range(len(items))]

    def claim_support(self, claims: list[str], contexts: list[str]) -> list[bool]:
        return self._ask("For each statement, is it directly supported by (inferable from) the context?",
                         claims, "\n\n".join(contexts))

    def claim_relevance(self, claims: list[str], question: str, task_type: TaskType) -> list[bool]:
        return self._ask("For each statement, does it directly address the task in the context "
                         "(rather than being off-topic, generic filler, or non-committal)?", claims, f"TASK: {question}")

    def chunk_relevance(self, chunks: list[str], claims: list[str]) -> list[bool]:
        return self._ask("For each item (a retrieved document chunk), was it useful for producing the answer "
                         "given in the context?", chunks, "ANSWER:\n" + "\n".join(claims))


# ---------- metrics ----------
def average_precision(relevance: list[bool]) -> float | None:
    if not relevance:
        return None
    hits, total = 0, 0.0
    for k, rel in enumerate(relevance, start=1):
        if rel:
            hits += 1
            total += hits / k
    return round(total / hits, 4) if hits else 0.0


def _claim_f1(answer_claims: list[str], reference_claims: list[str]) -> float:
    if not answer_claims and not reference_claims:
        return 1.0
    matched = lambda c, pool: any(min(_overlap(c, p), _overlap(p, c)) >= MATCH_THRESHOLD for p in pool)  # noqa: E731
    tp = sum(matched(c, reference_claims) for c in answer_claims)
    fp = len(answer_claims) - tp
    fn = sum(not matched(r, answer_claims) for r in reference_claims)
    return tp / (tp + 0.5 * (fp + fn)) if tp else 0.0


def evaluate_sample(sample: EvalSample, judge) -> EvalResult:
    claims = extract_claims(sample.task_type, sample.answer)
    support = judge.claim_support(claims, sample.contexts) if claims else []
    faithfulness = round(sum(support) / len(support), 4) if support else None

    answer_text = _flatten(sample.answer)
    on_topic = judge.claim_relevance(claims, sample.question, sample.task_type) if claims else []
    relevancy = round(sum(on_topic) / len(on_topic), 4) if on_topic else None

    ref_claims = extract_claims(sample.task_type, sample.reference) if sample.reference else []
    relevance = judge.chunk_relevance(sample.retrieved, ref_claims or claims) if sample.retrieved else []
    precision = average_precision(relevance)

    recall = correctness = None
    ref_support: list[bool] = []
    if sample.reference is not None:
        ref_support = judge.claim_support(ref_claims, sample.contexts) if ref_claims else []
        recall = round(sum(ref_support) / len(ref_support), 4) if ref_support else None
        semantic = max(0.0, cosine(embed(answer_text), embed(_flatten(sample.reference))))
        correctness = round(0.75 * _claim_f1(claims, ref_claims) + 0.25 * semantic, 4)

    return EvalResult(
        faithfulness=faithfulness, answer_relevancy=relevancy, context_precision=precision,
        context_recall=recall, answer_correctness=correctness,
        details={
            "judge": judge.name,
            "claims": [{"claim": c, "supported": s} for c, s in zip(claims, support)],
            "unsupported_claims": [c for c, s in zip(claims, support) if not s],
            "off_topic_claims": [c for c, r in zip(claims, on_topic) if not r],
            "chunk_relevance": relevance,
            "reference_claims": [{"claim": c, "supported": s} for c, s in zip(ref_claims, ref_support)],
        },
    )


def to_ragas_record(sample: EvalSample) -> dict:
    """Row in the column layout used by the `ragas` library, for offline evaluation with it."""
    return {
        "question": sample.question,
        "answer": json.dumps(sample.answer, ensure_ascii=False),
        "contexts": sample.contexts,
        "ground_truth": json.dumps(sample.reference, ensure_ascii=False) if sample.reference else None,
    }
