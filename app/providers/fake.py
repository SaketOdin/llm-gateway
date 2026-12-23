"""Deterministic fake provider for tests, CI, offline demos and load tests.

* Response text is derived from a hash of the prompt, so identical requests get
  identical answers (useful for asserting cache behaviour).
* Latency, 5xx error rate and 429 rate are configurable and driven by a seeded RNG,
  so a load-test run is reproducible.
* ``set_faults()`` lets the load test (or an operator in dev) inject an outage at
  runtime to exercise circuit breakers and failover.
* Tool use: when the request offers tools and the last user turn names one of them
  (and is not itself a tool result), the fake calls that tool, with the user's text
  as its ``query`` argument. That makes tool flows testable offline, deterministically.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from app.domain import Usage
from app.providers.base import (
    BlockDelta,
    BlockStart,
    BlockStop,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    StreamEnd,
    StreamEvent,
    TextDelta,
)

_WORDS = [
    "the", "gateway", "routes", "requests", "across", "providers", "with", "retries", "breakers",
    "and", "caching", "so", "teams", "get", "reliable", "low", "latency", "answers", "while",
    "finance", "gets", "accurate", "cost", "data",
]


@dataclass
class FakeFaults:
    latency_ms: float = 50.0
    jitter_ms: float = 10.0
    error_rate: float = 0.0  # probability of a 503
    rate_limit_rate: float = 0.0  # probability of a 429
    retry_after_s: float = 0.05
    fail_status: int = 503
    stream_chunk_ms: float = 2.0
    fail_mid_stream: bool = False  # emit one delta, then raise


def count_tokens(text: str) -> int:
    """Rough token count (whitespace words) - consistent, which is what tests need."""
    return max(1, len(text.split()))


class FakeProvider:
    def __init__(self, name: str, faults: FakeFaults | None = None, seed: int = 7) -> None:
        self.name = name
        self.faults = faults or FakeFaults()
        self._rng = random.Random(f"{seed}:{name}")
        self.calls = 0

    def set_faults(self, **changes: float | int | bool) -> FakeFaults:
        for key, value in changes.items():
            if not hasattr(self.faults, key):
                raise ValueError(f"unknown fault setting: {key}")
            setattr(self.faults, key, value)
        return self.faults

    # ------------------------------------------------------------------ helpers

    def _answer(self, req: ProviderRequest) -> str:
        digest = hashlib.sha256((req.model + req.system_text() + req.prompt_text()).encode()).digest()
        n_words = min(req.max_tokens, 12 + digest[0] % 20)
        words = [_WORDS[b % len(_WORDS)] for b in (digest * 4)[:n_words]]
        return " ".join(words).capitalize() + "."

    def _usage(self, req: ProviderRequest, text: str) -> Usage:
        prompt = req.system_text() + " " + req.prompt_text()
        return Usage(input_tokens=count_tokens(prompt), output_tokens=count_tokens(text))

    @staticmethod
    def _tool_call(req: ProviderRequest) -> dict[str, Any] | None:
        tools = req.settings.get("tools") or []
        if not tools or not req.messages:
            return None
        last = req.messages[-1]["content"]
        blocks = [{"type": "text", "text": last}] if isinstance(last, str) else last
        if any(b.get("type") == "tool_result" for b in blocks):
            return None
        text = " ".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
        for tool in tools:
            name = str(tool.get("name", ""))
            if name and name in text:
                digest = hashlib.sha256((name + text).encode()).hexdigest()[:20]
                return {"type": "tool_use", "id": f"toolu_fake_{digest}", "name": name,
                        "input": {"query": text[:200]}}
        return None

    async def _latency_and_faults(self) -> None:
        self.calls += 1
        f = self.faults
        delay = max(0.0, f.latency_ms + self._rng.uniform(-f.jitter_ms, f.jitter_ms)) / 1000
        roll = self._rng.random()
        if roll < f.rate_limit_rate:
            await asyncio.sleep(delay / 10)
            raise ProviderError(
                f"{self.name}: rate limited", status=429, retryable=True, retry_after=f.retry_after_s
            )
        if roll < f.rate_limit_rate + f.error_rate:
            await asyncio.sleep(delay / 10)
            raise ProviderError(f"{self.name}: upstream unavailable", status=f.fail_status, retryable=True)
        await asyncio.sleep(delay)

    # ------------------------------------------------------------------ port

    async def complete(self, req: ProviderRequest) -> ProviderResponse:
        await self._latency_and_faults()
        call = self._tool_call(req)
        if call is not None:
            return ProviderResponse(
                id=f"msg_fake_{uuid.uuid4().hex[:16]}", model=req.model, text="", stop_reason="tool_use",
                usage=self._usage(req, json.dumps(call["input"])), content=[call],
            )
        text = self._answer(req)
        return ProviderResponse(
            id=f"msg_fake_{uuid.uuid4().hex[:16]}",
            model=req.model,
            text=text,
            stop_reason="end_turn",
            usage=self._usage(req, text),
        )

    async def stream(self, req: ProviderRequest) -> AsyncIterator[StreamEvent]:
        await self._latency_and_faults()  # time-to-first-token
        call = self._tool_call(req)
        if call is not None:
            raw = json.dumps(call["input"])
            yield BlockStart(0, {"type": "tool_use", "id": call["id"], "name": call["name"], "input": {}})
            for i in range(0, len(raw), 16):
                yield BlockDelta(0, {"type": "input_json_delta", "partial_json": raw[i:i + 16]})
            yield BlockStop(0)
            yield StreamEnd(id=f"msg_fake_{uuid.uuid4().hex[:16]}", model=req.model, stop_reason="tool_use",
                            usage=self._usage(req, raw), content=[call])
            return
        text = self._answer(req)
        words = text.split(" ")
        for i, word in enumerate(words):
            yield TextDelta(word if i == 0 else " " + word)
            if self.faults.fail_mid_stream:
                raise ProviderError(f"{self.name}: connection reset mid-stream", retryable=True)
            if self.faults.stream_chunk_ms:
                await asyncio.sleep(self.faults.stream_chunk_ms / 1000)
        yield StreamEnd(
            id=f"msg_fake_{uuid.uuid4().hex[:16]}",
            model=req.model,
            stop_reason="end_turn",
            usage=self._usage(req, text),
        )

    async def close(self) -> None:
        return None
