"""Embedder port + a deterministic, offline hashing embedder.

``HashingEmbedder`` is the "feature hashing" trick: unigrams and bigrams are hashed
into a fixed-size signed vector, then L2-normalised so cosine similarity is a dot
product. It needs no model download or network, is fully deterministic (blake2b, not
Python's salted ``hash``), and is good at catching *near-duplicate* prompts
(whitespace, casing, punctuation, a reordered clause).

It does NOT understand paraphrase ("cancel my order" vs "stop my purchase"). In
production swap in a real embedding model behind the same ``Embedder`` port - and
re-tune ``GW_SEMANTIC_THRESHOLD`` for it, because similarity distributions differ
completely between embedders.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = _TOKEN.findall(text.lower())
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for feat in self._features(text):
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
            vec[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec


def cosine(a: list[float], b: list[float]) -> float:
    """Dot product of two L2-normalised vectors."""
    return sum(x * y for x, y in zip(a, b, strict=False))
