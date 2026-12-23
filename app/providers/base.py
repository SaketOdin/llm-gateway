"""Provider port: the only interface the gateway core knows about.

Adapters translate a normalised ``ProviderRequest`` into a vendor call and map
vendor errors onto ``ProviderError`` with a *retryable* classification. Keeping
that classification inside the adapter means the retry / circuit-breaker logic is
provider-agnostic and unit-testable with the fake provider.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.domain import Effort, Usage


@dataclass(frozen=True)
class ProviderRequest:
    model: str  # concrete, provider-specific model id (e.g. "anthropic.claude-opus-5-5")
    system: str | list[dict[str, Any]]  # a string, or text blocks when they carry cache_control
    messages: list[dict[str, Any]]  # [{"role": ..., "content": str | [blocks]}]
    max_tokens: int
    stop_sequences: list[str] | None = None
    effort: Effort | None = None
    # tools, tool_choice, thinking, output_config, temperature, top_p, top_k - forwarded as sent
    settings: dict[str, Any] = field(default_factory=dict)

    def system_text(self) -> str:
        if isinstance(self.system, str):
            return self.system
        return "".join(str(b.get("text", "")) for b in self.system)

    def prompt_text(self) -> str:
        """All text in the conversation (fake provider and rough token counts)."""
        parts: list[str] = []
        for m in self.messages:
            c = m["content"]
            if isinstance(c, str):
                parts.append(c)
                continue
            for b in c:
                if b.get("type") == "text":
                    parts.append(str(b.get("text", "")))
                elif b.get("type") == "tool_result":
                    rc = b.get("content")
                    parts.append(rc if isinstance(rc, str) else str(rc or ""))
        return "|".join(parts)


@dataclass
class ProviderResponse:
    id: str
    model: str  # model that actually served the request (may differ after a refusal fallback)
    text: str  # the text blocks joined
    stop_reason: str | None
    usage: Usage
    content: list[dict[str, Any]] | None = None  # every block (text, tool_use, thinking...); None = [text]

    def blocks(self) -> list[dict[str, Any]]:
        return self.content if self.content is not None else [{"type": "text", "text": self.text}]


@dataclass
class TextDelta:
    """Text for a single implicit text block (simple providers such as the fake)."""

    text: str


@dataclass
class BlockStart:
    index: int
    block: dict[str, Any]


@dataclass
class BlockDelta:
    index: int
    delta: dict[str, Any]  # text_delta, input_json_delta, thinking_delta, signature_delta...


@dataclass
class BlockStop:
    index: int


@dataclass
class StreamEnd:
    id: str
    model: str
    stop_reason: str | None
    usage: Usage
    content: list[dict[str, Any]] | None = None  # the complete message's blocks, for the cache


StreamEvent = TextDelta | BlockStart | BlockDelta | BlockStop | StreamEnd


class ProviderError(Exception):
    """Normalised upstream failure.

    ``retryable`` is True for transient conditions only: 429, 408, 409, 5xx/529,
    timeouts and connection errors. 4xx client errors are never retried - retrying a
    malformed request just multiplies cost and latency.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after


def is_retryable_status(status: int | None) -> bool:
    if status is None:
        return True  # timeout / connection reset
    return status in (408, 409, 429) or status >= 500


class Provider(Protocol):
    name: str

    async def complete(self, req: ProviderRequest) -> ProviderResponse: ...

    def stream(self, req: ProviderRequest) -> AsyncIterator[StreamEvent]: ...

    async def close(self) -> None: ...
