"""Startup warm-up and runtime status of the Hugging Face components.

Each component falls back silently-but-logged when its model cannot be loaded, so the health
endpoint reports what is *actually* active rather than what is configured.
"""
import logging
import threading

from app.config import get_settings

log = logging.getLogger(__name__)
STATUS: dict[str, str] = {"embedding": "loading", "phi_ner": "loading", "eval_judge": "loading"}


def _embedding() -> str:
    from app.rag.embeddings import get_embedder

    return get_embedder().name


def _phi_ner() -> str:
    from app.phi import get_ner_detector

    if not get_settings().phi_ner_model:
        return "disabled"
    detector = get_ner_detector()
    return detector.name if detector else "unavailable (pattern-only masking)"


def _eval_judge() -> str:
    mode = get_settings().eval_mode
    if mode == "nli":
        from app.evaluation.service import get_nli_judge

        judge = get_nli_judge()
        return judge.name if judge else "heuristic (NLI model unavailable)"
    return mode


def warm_up() -> None:
    for key, probe in (("embedding", _embedding), ("phi_ner", _phi_ner), ("eval_judge", _eval_judge)):
        try:
            STATUS[key] = probe()
        except Exception as exc:  # noqa: BLE001
            STATUS[key] = f"error: {exc}"
            log.exception("Warm-up of %s failed", key)
    log.info("ML components ready: %s", STATUS)


def start_warm_up() -> threading.Thread:
    """Load models in the background so the first masking / scoring request is not slow."""
    thread = threading.Thread(target=warm_up, name="hf-warm-up", daemon=True)
    thread.start()
    return thread
