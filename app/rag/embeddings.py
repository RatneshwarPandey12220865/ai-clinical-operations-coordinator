"""Local embedding function.

Uses signed feature hashing over unigrams + bigrams (no model download, no
network). Swap `embed` for a sentence-transformer or an embeddings API in
production; the store only depends on the vector interface.
"""
import hashlib
import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the to was were will with this".split()
)


def _tokens(text: str) -> list[str]:
    words = [w for w in _TOKEN_RE.findall(text.lower()) if w not in _STOPWORDS]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def embed(text: str, dim: int = 512) -> list[float]:
    vec = [0.0] * dim
    for tok in _tokens(text):
        h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "little")
        vec[h % dim] += 1.0 if (h >> 63) & 1 else -1.0
    # sublinear scaling + L2 normalisation
    vec = [math.copysign(math.log1p(abs(v)), v) for v in vec]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # vectors are pre-normalised
