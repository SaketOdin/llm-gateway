"""Provider port: the only interface the gateway core knows about.

Adapters translate a normalised ``ProviderRequest`` into a vendor call and map
vendor errors onto ``ProviderError`` with a *retryable* classification. Keeping
that classification inside the adapter means the retry / circuit-breaker logic is
provider-agnostic and unit-testable with the fake provider.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from app.domain import Effort, Usage


@dataclass(frozen=True)
class ProviderRequest:
    model: str  # concrete, provider-specific model id (e.g. "anthropic.claude-opus-5-5")
    system: str
    messages: list[dict[str, str]]  # [{"role": ..., "content": ...}]
    max_tokens: int
    stop_sequences: list[str] | None = None
    effort: Effort | None = None


@dataclass
class ProviderResponse:
    id: str
    model: str  # model that actually served the request (may differ after a refusal fallback)
    text: str
    stop_reason: str | None
    usage: Usage


@dataclass
class TextDelta:
    text: str


@dataclass
class StreamEnd:
    id: str
    model: str
    stop_reason: str | None
    usage: Usage


StreamEvent = TextDelta | StreamEnd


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
