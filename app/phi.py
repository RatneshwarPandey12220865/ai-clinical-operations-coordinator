"""PHI de-identification layer.

Three passes run over any text before it is embedded or sent to an LLM:
  1. Known identifiers  - the patient's own name, MRN, DOB, phone, etc. pulled
                          from the authorised record (high precision).
  2. Pattern detection  - regexes for HIPAA Safe Harbor identifier classes
                          (SSN, phone, email, dates, MRNs, titled names, addresses).
  3. Transformer NER    - a Hugging Face clinical de-identification model
                          (default obi/deid_roberta_i2b2) for free-text names, hospitals,
                          locations, ages and dates the patterns miss.

Every replaced value maps to a stable token (e.g. [PATIENT_NAME], [PHONE_1]).
The token map is kept encrypted server-side so approved outputs can be
re-identified for authorised staff only.
"""
import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache

from app.config import get_settings

log = logging.getLogger(__name__)

# Ordered: more specific patterns first so they win over generic ones.
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("MRN", re.compile(r"\b(?:MRN|Medical Record(?: Number)?)[\s:#-]*([A-Z0-9-]{4,})\b", re.I)),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}(?!\d)")),
    ("DATE", re.compile(
        r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|"
        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b")),
    ("ADDRESS", re.compile(
        r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Way|Court|Ct)\b\.?")),
    ("ZIP", re.compile(r"(?<=\b[A-Z]{2}\s)\d{5}(?:-\d{4})?\b")),
    ("PERSON", re.compile(
        r"\b(?:(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+|(?:Patient|Pt|Name)\s*:\s*)([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b")),
]

# For these patterns only the captured group is the identifier; the prefix is kept.
_GROUP_PATTERNS = {"MRN", "PERSON"}


# i2b2 de-identification labels -> token labels
NER_LABELS = {"PATIENT": "PERSON", "STAFF": "STAFF", "AGE": "AGE", "DATE": "DATE", "PHONE": "PHONE", "ID": "ID",
              "EMAIL": "EMAIL", "LOCATION": "LOCATION", "HOSP": "HOSPITAL", "PATORG": "ORG", "OTHERPHI": "PHI",
              "PER": "PERSON", "LOC": "LOCATION", "ORG": "ORG"}  # CoNLL-style models also work
_TOKEN_SPAN_RE = re.compile(r"\[[A-Z][A-Z0-9_]*\]")
_MERGE_GAP_RE = re.compile(r"[\s\-.,/']{0,3}")
_NER_WINDOW = 1200  # characters per inference window (keeps inputs well under 512 tokens)


class NERDetector:
    """Token-classification model wrapper returning merged character spans."""

    def __init__(self, model_name: str, threshold: float = 0.5, cache_dir: str | None = None) -> None:
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        model = AutoModelForTokenClassification.from_pretrained(model_name, cache_dir=cache_dir)
        self._pipe = pipeline("token-classification", model=model, tokenizer=tokenizer,
                              aggregation_strategy="simple", device=-1)
        self.name, self.threshold = model_name, threshold
        self._lock = threading.Lock()

    @staticmethod
    def _windows(text: str):
        start = 0
        while start < len(text):
            end = min(len(text), start + _NER_WINDOW)
            if end < len(text):  # prefer to cut at a line or sentence boundary
                cut = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
                end = cut + 1 if cut > start + _NER_WINDOW // 2 else end
            yield start, text[start:end]
            start = end

    def spans(self, text: str) -> list[tuple[int, int, str]]:
        raw = []
        for offset, window in self._windows(text):
            with self._lock:
                entities = self._pipe(window)
            for e in entities:
                label = NER_LABELS.get(str(e["entity_group"]).upper())
                if label and float(e["score"]) >= self.threshold:
                    raw.append((offset + int(e["start"]), offset + int(e["end"]), label))
        raw.sort()
        merged: list[list] = []
        for start, end, label in raw:
            # Sub-word pieces of one entity ("555-", "201-", "98") come back as separate groups.
            if merged and merged[-1][2] == label and _MERGE_GAP_RE.fullmatch(text[merged[-1][1]:start]):
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end, label])
        return [(s, e, lbl) for s, e, lbl in merged]


@lru_cache
def get_ner_detector() -> NERDetector | None:
    settings = get_settings()
    if not settings.phi_ner_model:
        return None
    try:
        return NERDetector(settings.phi_ner_model, settings.phi_ner_threshold, settings.hf_cache_dir or None)
    except Exception as exc:  # noqa: BLE001 - library missing, no network, bad model id
        log.warning("PHI NER model %s unavailable (%s); masking continues with known-identifier and "
                    "pattern passes only", settings.phi_ner_model, exc)
        return None


@dataclass
class MaskResult:
    text: str
    mapping: dict[str, str]
    entities_found: int


@dataclass
class PHIMasker:
    mapping: dict[str, str] = field(default_factory=dict)  # token -> original
    _reverse: dict[str, str] = field(default_factory=dict)  # normalised original -> token
    _known: list[tuple[str, str]] = field(default_factory=list)  # (value, token)
    _counters: dict[str, int] = field(default_factory=dict)
    entities_found: int = 0
    namespace: str = ""  # keeps pattern tokens unique across documents, e.g. [PHONE_D3_1]
    use_ner: bool = True

    # ---- registration -------------------------------------------------
    def add_known(self, label: str, value: str | None) -> None:
        if not value or not str(value).strip():
            return
        value = str(value).strip()
        token = f"[{label}]"
        self.mapping[token] = value
        self._reverse[value.lower()] = token
        self._known.append((value, token))

    @classmethod
    def for_patient(cls, patient, namespace: str = "") -> "PHIMasker":
        m = cls(namespace=namespace)
        m.add_known("PATIENT_NAME", f"{patient.first_name} {patient.last_name}")
        m.add_known("PATIENT_NAME_REVERSED", f"{patient.last_name}, {patient.first_name}")
        m.add_known("PATIENT_LAST_NAME", patient.last_name)
        m.add_known("PATIENT_FIRST_NAME", patient.first_name)
        m.add_known("MRN", patient.mrn)
        m.add_known("PATIENT_PHONE", patient.phone)
        m.add_known("PATIENT_EMAIL", patient.email)
        m.add_known("PATIENT_ADDRESS", patient.address)
        m.add_known("INSURANCE_MEMBER_ID", patient.insurance_member_id)
        if patient.dob:
            m.add_known("DOB", patient.dob)
            try:
                d = date.fromisoformat(patient.dob)
                m.add_known("DOB_US", f"{d.month:02d}/{d.day:02d}/{d.year}")
                m.add_known("DOB_US_SHORT", f"{d.month}/{d.day}/{d.year}")
            except ValueError:
                pass
        return m

    # ---- masking -----------------------------------------------------
    def _token_for(self, label: str, value: str) -> str:
        key = value.strip().lower()
        if key in self._reverse:
            return self._reverse[key]
        self._counters[label] = self._counters.get(label, 0) + 1
        ns = f"{self.namespace}_" if self.namespace else ""
        token = f"[{label}_{ns}{self._counters[label]}]"
        self.mapping[token] = value.strip()
        self._reverse[key] = token
        return token

    def mask(self, text: str | None) -> str:
        if not text:
            return text or ""
        # Pass 1: known identifiers, longest first so full names beat surnames.
        for value, token in sorted(self._known, key=lambda vt: len(vt[0]), reverse=True):
            pattern = re.compile(rf"(?<![\w\[]){re.escape(value)}(?![\w\]])", re.I)
            text, n = pattern.subn(token, text)
            self.entities_found += n

        # Pass 2: generic patterns.
        for label, pattern in _PATTERNS:
            def repl(match: re.Match, label=label) -> str:
                self.entities_found += 1
                if label in _GROUP_PATTERNS and match.groups():
                    whole, value = match.group(0), match.group(1)
                    return whole[: match.start(1) - match.start(0)] + self._token_for(label, value)
                return self._token_for(label, match.group(0))

            text = pattern.sub(repl, text)

        # Pass 3: transformer NER over what the first two passes left behind.
        detector = get_ner_detector() if self.use_ner else None
        if detector is not None:
            text = self._mask_ner(text, detector)
        return text

    def _mask_ner(self, text: str, detector: NERDetector) -> str:
        protected = [(m.start(), m.end()) for m in _TOKEN_SPAN_RE.finditer(text)]
        for start, end, label in sorted(detector.spans(text), reverse=True):  # right-to-left keeps offsets valid
            value = text[start:end].strip(" ,.;:'\"()")
            if len(value) < 2 or any(start < pe and end > ps for ps, pe in protected):
                continue
            lead = text[start:end].find(value)
            self.entities_found += 1
            text = text[:start + lead] + self._token_for(label, value) + text[start + lead + len(value):]
        return text

    def result(self, text: str) -> MaskResult:
        masked = self.mask(text)
        return MaskResult(masked, dict(self.mapping), self.entities_found)


def unmask(value, mapping: dict[str, str] | None):
    """Re-identify tokens in a string / list / dict using a stored token map."""
    if not mapping:
        return value
    if isinstance(value, str):
        for token in sorted(mapping, key=len, reverse=True):
            value = value.replace(token, mapping[token])
        return value
    if isinstance(value, list):
        return [unmask(v, mapping) for v in value]
    if isinstance(value, dict):
        return {k: unmask(v, mapping) for k, v in value.items()}
    return value


def contains_known_phi(text: str, patient) -> list[str]:
    """Leak detector: which of the patient's direct identifiers appear verbatim in `text`."""
    leaks = []
    checks = {
        "first_name": patient.first_name, "last_name": patient.last_name, "mrn": patient.mrn,
        "dob": patient.dob, "phone": patient.phone, "email": patient.email,
    }
    for name, value in checks.items():
        if value and re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, re.I):
            leaks.append(name)
    return leaks
