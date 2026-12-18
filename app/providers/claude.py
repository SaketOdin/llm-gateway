"""Claude adapters: Anthropic API (first party), Amazon Bedrock and Google Vertex AI.

All three use the official ``anthropic`` Python SDK, which exposes the same
``messages.create`` / ``messages.stream`` surface for every platform, so a single
adapter class covers them; only client construction differs.

Design notes
* ``max_retries=0`` on every SDK client: the gateway owns retries, backoff and
  failover. Leaving SDK retries on would multiply attempts (SDK x gateway) and hide
  failures from the circuit breaker - classic retry amplification.
* Credentials are never passed explicitly; each client resolves them from its
  standard chain (``ANTHROPIC_API_KEY`` / ``ant auth login`` profile, AWS credential
  chain, GCP Application Default Credentials), injected from a secret store in prod.
* Current models: thinking is adaptive by default, so we omit ``thinking``; depth is
  controlled with ``output_config.effort``. Sampling parameters and
  ``budget_tokens`` are never sent.
* On the first-party API, Opus/Sonnet requests opt into the server-side refusal
  fallback; ``response.model`` then reports the model that actually served, and
  that is what we bill.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Literal

import anthropic

from app.domain import Usage
from app.providers.base import (
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    StreamEnd,
    StreamEvent,
    TextDelta,
    is_retryable_status,
)

PlatformKind = Literal["anthropic", "bedrock", "vertex"]

# Models that accept the server-side `fallbacks` parameter (first-party API only).
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _map_error(exc: Exception, provider: str) -> ProviderError:
    if isinstance(exc, anthropic.APITimeoutError):
        return ProviderError(f"{provider}: timeout", retryable=True)
    if isinstance(exc, anthropic.APIConnectionError):
        return ProviderError(f"{provider}: connection error", retryable=True)
    if isinstance(exc, anthropic.APIStatusError):
        retry_after: float | None = None
        raw = exc.response.headers.get("retry-after") if exc.response is not None else None
        if raw:
            try:
                retry_after = float(raw)
            except ValueError:
                retry_after = None
        return ProviderError(
            f"{provider}: HTTP {exc.status_code}",
            status=exc.status_code,
            retryable=is_retryable_status(exc.status_code),
            retry_after=retry_after,
        )
    return ProviderError(f"{provider}: {type(exc).__name__}", retryable=False)


def _usage(raw: Any) -> Usage:
    return Usage(
        input_tokens=getattr(raw, "input_tokens", 0) or 0,
        output_tokens=getattr(raw, "output_tokens", 0) or 0,
        cache_read_input_tokens=getattr(raw, "cache_read_input_tokens", 0) or 0,
        cache_creation_input_tokens=getattr(raw, "cache_creation_input_tokens", 0) or 0,
    )


class ClaudeProvider:
    def __init__(
        self,
        name: str,
        client: Any,
        kind: PlatformKind,
        refusal_fallback: bool = False,
    ) -> None:
        self.name = name
        self._client = client
        self._kind = kind
        self._refusal_fallback = refusal_fallback and kind == "anthropic"

    def _call(self, req: ProviderRequest) -> tuple[Any, dict[str, Any]]:
        """Return the messages resource to call and its keyword arguments."""
        kwargs: dict[str, Any] = {
            "model": req.model,
            "max_tokens": req.max_tokens,
            "messages": req.messages,
        }
        if req.system:
            kwargs["system"] = req.system
        if req.stop_sequences:
            kwargs["stop_sequences"] = req.stop_sequences
        if req.effort:
            kwargs["output_config"] = {"effort": req.effort}
        if self._refusal_fallback and req.model in _FALLBACK_MODELS:
            kwargs["betas"] = [_FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
            return self._client.beta.messages, kwargs
        return self._client.messages, kwargs

    async def complete(self, req: ProviderRequest) -> ProviderResponse:
        resource, kwargs = self._call(req)
        try:
            msg = await resource.create(**kwargs)
        except Exception as exc:
            raise _map_error(exc, self.name) from exc
        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
        return ProviderResponse(
            id=msg.id, model=msg.model, text=text, stop_reason=msg.stop_reason, usage=_usage(msg.usage)
        )

    async def stream(self, req: ProviderRequest) -> AsyncIterator[StreamEvent]:
        resource, kwargs = self._call(req)
        try:
            async with resource.stream(**kwargs) as stream:
                async for event in stream:
                    if event.type == "text":
                        yield TextDelta(event.text)
                final = await stream.get_final_message()
        except ProviderError:
            raise
        except Exception as exc:
            raise _map_error(exc, self.name) from exc
        yield StreamEnd(
            id=final.id, model=final.model, stop_reason=final.stop_reason, usage=_usage(final.usage)
        )

    async def close(self) -> None:
        await self._client.close()


def build_claude_provider(
    kind: PlatformKind,
    *,
    name: str,
    timeout_s: float,
    refusal_fallback: bool = False,
    aws_region: str | None = None,
    gcp_project_id: str | None = None,
    gcp_region: str | None = None,
) -> ClaudeProvider:
    client: Any
    if kind == "anthropic":
        # Zero-arg credentials: ANTHROPIC_API_KEY, or an `ant auth login` profile.
        client = anthropic.AsyncAnthropic(max_retries=0, timeout=timeout_s)
    elif kind == "bedrock":
        # Bedrock Mantle (Messages-API endpoint); model ids take the `anthropic.` prefix.
        client = anthropic.AsyncAnthropicBedrockMantle(
            aws_region=aws_region, max_retries=0, timeout=timeout_s
        )
    else:
        if not gcp_project_id:
            raise ValueError("GW_VERTEX_PROJECT_ID is required for the vertex provider")
        client = anthropic.AsyncAnthropicVertex(
            project_id=gcp_project_id, region=gcp_region or "global", max_retries=0, timeout=timeout_s
        )
    return ClaudeProvider(name, client, kind, refusal_fallback=refusal_fallback)
