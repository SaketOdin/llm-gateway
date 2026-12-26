"""Response caching: exact-match + semantic, both tenant-namespaced.

Lookup order: exact (O(1) hash) -> semantic (nearest neighbour above a high
threshold) -> provider.

What is cacheable (``CachePolicy``)
* Every request is eligible for the **exact** cache unless the caller sends
  ``Cache-Control: no-cache`` (skip lookup) or ``no-store`` (skip lookup and write).
  An exact hit returns one valid sample of the model's output for byte-identical
  input; callers that need a fresh sample every time opt out with the header.
* The **semantic** cache is far riskier (a false positive returns an answer to a
  *different* question), so it is limited to single-turn requests with a short
  prompt, and the scope key includes tenant, alias, system prompt, max_tokens,
  effort and stop sequences - only the user text is compared fuzzily. Even then the two
  prompts must have the same words in the same order, ignoring case, punctuation and a few
  filler words (``wording``): in a long prompt "Monday" -> "Friday" or "7%" -> "19%"
  barely moves the similarity score but needs a different answer.

Tenant isolation: every key and every semantic scope starts with the tenant id, so
one tenant can never be served another tenant's cached completion. Keys are also
namespaced by provider mode, so answers from the fake providers are never served in
live mode (or the other way round) when both share one Redis.
"""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Protocol

from redis.asyncio import Redis

from app.domain import CacheResult, MessagesRequest
from app.embeddings import Embedder, cosine

# ----------------------------------------------------------------- exact cache port


class KVCache(Protocol):
    async def get(self, key: str) -> str | None: ...
    async def set(self, key: str, value: str, ttl: int) -> None: ...


class MemoryKVCache:
    """Bounded LRU with TTL (single process)."""

    def __init__(self, max_entries: int = 50_000) -> None:
        self._data: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self._max = max_entries

    async def get(self, key: str) -> str | None:
        item = self._data.get(key)
        if item is None:
            return None
        if item[1] < time.monotonic():
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return item[0]

    async def set(self, key: str, value: str, ttl: int) -> None:
        self._data[key] = (value, time.monotonic() + ttl)
        self._data.move_to_end(key)
        while len(self._data) > self._max:
            self._data.popitem(last=False)


class RedisKVCache:
    def __init__(self, redis: Redis) -> None:
        self._r = redis

    async def get(self, key: str) -> str | None:
        value = await self._r.get(key)
        return value.decode() if isinstance(value, bytes) else value

    async def set(self, key: str, value: str, ttl: int) -> None:
        await self._r.set(key, value, ex=ttl)


# -------------------------------------------------------------- semantic index port


_FILLER = frozenset({"please", "hi", "hello", "hey", "thanks"})


def wording(text: str) -> str:
    """Digest of the words that can change the answer. Symbols inside a word ("-5", "50%", "c++") count."""
    tokens = (t.strip(".,!?;:\"'()[]") for t in text.lower().split())
    return hashlib.sha256(" ".join(t for t in tokens if t and t not in _FILLER).encode()).hexdigest()[:32]


class SemanticIndex(Protocol):
    async def search(self, scope: str, vector: list[float], words: str) -> tuple[float, str] | None:
        """Return (similarity, payload) of the nearest entry in ``scope`` with the same ``wording``."""
        ...

    async def add(self, scope: str, vector: list[float], words: str, payload: str, ttl: int) -> None: ...


class MemorySemanticIndex:
    def __init__(self, max_entries_per_scope: int = 1000) -> None:
        self._scopes: dict[str, list[tuple[list[float], str, str, float]]] = {}
        self._max = max_entries_per_scope

    async def search(self, scope: str, vector: list[float], words: str) -> tuple[float, str] | None:
        now = time.monotonic()
        entries = [e for e in self._scopes.get(scope, []) if e[3] > now]
        self._scopes[scope] = entries
        best: tuple[float, str] | None = None
        for vec, entry_words, payload, _ in entries:
            if entry_words != words:
                continue
            score = cosine(vector, vec)
            if best is None or score > best[0]:
                best = (score, payload)
        return best

    async def add(self, scope: str, vector: list[float], words: str, payload: str, ttl: int) -> None:
        entries = self._scopes.setdefault(scope, [])
        entries.append((vector, words, payload, time.monotonic() + ttl))
        if len(entries) > self._max:
            del entries[: len(entries) - self._max]


def _pack(vector: list[float]) -> str:
    return base64.b64encode(struct.pack(f"{len(vector)}f", *vector)).decode()


def _unpack(raw: str) -> list[float]:
    data = base64.b64decode(raw)
    return list(struct.unpack(f"{len(data) // 4}f", data))


class RedisSemanticIndex:
    """Shared semantic index: one capped Redis list per scope, brute-force scan.

    Brute force is fine for the bounded per-scope sizes used here (hundreds of
    entries, float32-packed). At larger scale use a real ANN index (Redis Query
    Engine HNSW / pgvector) behind this same port - see docs/ARCHITECTURE.md.
    """

    def __init__(self, redis: Redis, max_entries_per_scope: int = 500) -> None:
        self._r = redis
        self._max = max_entries_per_scope

    async def search(self, scope: str, vector: list[float], words: str) -> tuple[float, str] | None:
        raw_entries: list[Any] = await self._r.lrange(f"sem:{scope}", 0, self._max - 1)
        best: tuple[float, str] | None = None
        for raw in raw_entries:
            entry = json.loads(raw)
            if entry.get("w") != words:  # also skips entries written before "w" existed
                continue
            score = cosine(vector, _unpack(entry["v"]))
            if best is None or score > best[0]:
                best = (score, entry["p"])
        return best

    async def add(self, scope: str, vector: list[float], words: str, payload: str, ttl: int) -> None:
        key = f"sem:{scope}"
        pipe = self._r.pipeline()
        pipe.lpush(key, json.dumps({"v": _pack(vector), "w": words, "p": payload}))
        pipe.ltrim(key, 0, self._max - 1)
        pipe.expire(key, ttl)
        await pipe.execute()


# ------------------------------------------------------------------- the service


@dataclass(frozen=True)
class CacheDirectives:
    read: bool = True
    write: bool = True

    @classmethod
    def from_header(cls, cache_control: str | None) -> CacheDirectives:
        value = (cache_control or "").lower()
        if "no-store" in value:
            return cls(read=False, write=False)
        if "no-cache" in value:
            return cls(read=False, write=True)
        return cls()


@dataclass
class CachedCompletion:
    text: str
    model: str
    provider: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    content: list[dict[str, Any]] | None = None  # every block; None = one text block (older entries)

    def blocks(self) -> list[dict[str, Any]]:
        return self.content if self.content is not None else [{"type": "text", "text": self.text}]

    def dumps(self) -> str:
        return json.dumps(self.__dict__)

    @classmethod
    def loads(cls, raw: str) -> CachedCompletion:
        return cls(**json.loads(raw))


class ResponseCache:
    def __init__(
        self,
        kv: KVCache,
        semantic: SemanticIndex | None,
        embedder: Embedder,
        *,
        ttl_s: int = 3600,
        threshold: float = 0.95,
        max_prompt_chars: int = 2000,
        enabled: bool = True,
        namespace: str = "",
    ) -> None:
        self._kv = kv
        self._semantic = semantic
        self._embedder = embedder
        self._ttl = ttl_s
        self._threshold = threshold
        self._max_prompt_chars = max_prompt_chars
        self.enabled = enabled
        self._ns = f"{namespace}:" if namespace else ""

    # -------------------------------------------------------------- keys

    def exact_key(self, tenant: str, req: MessagesRequest) -> str:
        return f"cache:{self._ns}{tenant}:{req.fingerprint()}"

    def semantic_scope(self, tenant: str, req: MessagesRequest) -> str | None:
        """None when the request is not eligible for semantic caching."""
        if self._semantic is None or len(req.messages) != 1 or not req.is_text_only():
            return None  # tools, images, documents: exact matches only
        if len(req.messages[0].text()) > self._max_prompt_chars:
            return None
        scope = json.dumps(
            [req.model, req.system_text(), req.max_tokens, req.effort, req.stop_sequences or [],
             req.model_settings()],
            sort_keys=True,
        )
        return f"{self._ns}{tenant}:{hashlib.sha256(scope.encode()).hexdigest()[:32]}"

    # -------------------------------------------------------------- API

    async def lookup(
        self, tenant: str, req: MessagesRequest
    ) -> tuple[CacheResult, CachedCompletion | None, float | None]:
        """Return (result, completion, semantic_similarity)."""
        if not self.enabled:
            return "bypass", None, None
        raw = await self._kv.get(self.exact_key(tenant, req))
        if raw is not None:
            return "exact", CachedCompletion.loads(raw), 1.0
        scope = self.semantic_scope(tenant, req)
        if scope is not None and self._semantic is not None:
            text = req.messages[0].text()
            hit = await self._semantic.search(scope, self._embedder.embed(text), wording(text))
            if hit is not None and hit[0] >= self._threshold:
                return "semantic", CachedCompletion.loads(hit[1]), hit[0]
            return "miss", None, hit[0] if hit else None
        return "miss", None, None

    async def store(self, tenant: str, req: MessagesRequest, completion: CachedCompletion) -> None:
        if not self.enabled:
            return
        payload = completion.dumps()
        await self._kv.set(self.exact_key(tenant, req), payload, self._ttl)
        scope = self.semantic_scope(tenant, req)
        if scope is not None and self._semantic is not None:
            text = req.messages[0].text()
            await self._semantic.add(scope, self._embedder.embed(text), wording(text), payload, self._ttl)
