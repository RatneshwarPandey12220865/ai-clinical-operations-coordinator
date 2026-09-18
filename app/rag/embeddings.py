"""Embedding backends for RAG retrieval and semantic similarity.

  sentence-transformers  Hugging Face sentence embedding model (default: all-MiniLM-L6-v2, 384-d)
  hashing                signed feature hashing over unigrams + bigrams; no model, no download

Each stored chunk records the embedder that produced it (`DocumentChunk.embedding_model`), so
vectors from different models are never compared. Switching models requires a re-index
(`python -m scripts.reindex_embeddings`), which also runs automatically on startup.
"""
import hashlib
import logging
import math
import re
import threading
from functools import lru_cache
from typing import Protocol

from app.config import get_settings

log = logging.getLogger(__name__)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the to was were will with this".split()
)


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one L2-normalised vector per text."""


def _tokens(text: str) -> list[str]:
    words = [w for w in _TOKEN_RE.findall(text.lower()) if w not in _STOPWORDS]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def _hash_embed(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    for tok in _tokens(text):
        h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "little")
        vec[h % dim] += 1.0 if (h >> 63) & 1 else -1.0
    vec = [math.copysign(math.log1p(abs(v)), v) for v in vec]  # sublinear scaling
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HashingEmbedder:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [_hash_embed(t, self.dim) for t in texts]


class SentenceTransformerEmbedder:
    """Hugging Face sentence-transformers model, loaded lazily and shared across threads."""

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        self.name = model_name
        self._cache_dir = cache_dir or None
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.name, cache_folder=self._cache_dir, device="cpu")
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]


@lru_cache
def get_embedder() -> Embedder:
    """The configured embedder; falls back to hashing if the HF model cannot be loaded."""
    settings = get_settings()
    if settings.embedding_backend == "sentence-transformers":
        embedder = SentenceTransformerEmbedder(settings.embedding_model, settings.hf_cache_dir)
        try:
            embedder.embed(["warm-up"])
            return embedder
        except Exception as exc:  # noqa: BLE001 - missing library, no network, bad model id
            log.warning("Embedding model %s unavailable (%s); falling back to hashing embeddings",
                        settings.embedding_model, exc)
    return HashingEmbedder(settings.embedding_dim)


def embed(text: str) -> list[float]:
    return get_embedder().embed([text])[0]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # vectors are pre-normalised
