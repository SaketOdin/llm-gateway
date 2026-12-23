"""Domain model: the gateway's public request/response schema and core value types.

The request body is the Anthropic Messages API, so existing clients can point their
base URL at the gateway:

* Content blocks: text, image, document, tool_use, tool_result, thinking and
  redacted_thinking, plus ``tools`` / ``tool_choice`` for tool use. Block bodies are
  passed through to the provider unchanged (only the ``type`` is checked), so new
  block fields work without a gateway release.
* Model settings - ``thinking``, ``output_config``, ``temperature``, ``top_p``,
  ``top_k`` - are forwarded as sent. Whether a model accepts them is the model's
  call: a rejection comes back as the provider's 400, not silently dropped.
* ``extra="forbid"`` on the request itself: an unknown top-level field is a 422,
  because silently ignoring it would change behaviour without telling the caller.
* The conversation must end with a ``user`` turn - assistant prefill is not
  supported by current Claude models.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Effort = Literal["low", "medium", "high", "xhigh", "max"]
CacheResult = Literal["miss", "exact", "semantic", "bypass"]


BlockType = Literal["text", "image", "document", "tool_use", "tool_result", "thinking", "redacted_thinking"]
# Rough token cost of non-text blocks for the pre-flight budget estimate (reconciled after the call).
IMAGE_TOKENS_ESTIMATE = 1600


class TextBlock(BaseModel):
    """A text block in ``system`` (``cache_control`` allowed, for prompt caching)."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["text"] = "text"
    text: str
    cache_control: dict[str, Any] | None = None


class ContentBlock(BaseModel):
    """Any Messages API content block. Only ``type`` is validated; the rest is passed through."""

    model_config = ConfigDict(extra="allow")
    type: BlockType

    def wire(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)

    def text_for_estimate(self) -> str:
        data = self.wire()
        if self.type == "text":
            return str(data.get("text", ""))
        if self.type == "image":
            return ""
        if self.type == "tool_result":
            c = data.get("content")
            if isinstance(c, str):
                return c
            return json.dumps(c or "")
        return json.dumps(data, ensure_ascii=False)


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str | list[ContentBlock]

    def text(self) -> str:
        """The message's text blocks joined (what semantic caching and estimates look at)."""
        if isinstance(self.content, str):
            return self.content
        return "".join(str(b.wire().get("text", "")) for b in self.content if b.type == "text")

    def is_text_only(self) -> bool:
        return isinstance(self.content, str) or all(b.type == "text" for b in self.content)

    def wire(self) -> dict[str, Any]:
        content: str | list[dict[str, Any]] = (
            self.content if isinstance(self.content, str) else [b.wire() for b in self.content]
        )
        return {"role": self.role, "content": content}

    def estimate_chars(self) -> tuple[int, int]:
        """(characters of text-like content, number of images)."""
        if isinstance(self.content, str):
            return len(self.content), 0
        chars = sum(len(b.text_for_estimate()) for b in self.content)
        return chars, sum(1 for b in self.content if b.type == "image")


class Tool(BaseModel):
    """A tool definition. ``name`` is required; the rest (schema, type, cache_control...) passes through."""

    model_config = ConfigDict(extra="allow")
    name: str


class MessagesRequest(BaseModel):
    """POST /v1/messages body (Anthropic Messages-shaped)."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(description="Model alias (e.g. 'smart', 'balanced', 'fast') or a routed model id")
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(ge=1, le=128_000)
    system: str | list[TextBlock] | None = None
    stream: bool = False
    stop_sequences: list[str] | None = Field(default=None, max_length=8)
    effort: Effort | None = Field(default=None, description="Shorthand for output_config.effort")
    metadata: dict[str, str] | None = None
    tools: list[Tool] | None = None
    tool_choice: dict[str, Any] | None = None
    thinking: dict[str, Any] | None = None
    output_config: dict[str, Any] | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None

    @model_validator(mode="after")
    def _check_turns(self) -> MessagesRequest:
        if self.messages[0].role != "user":
            raise ValueError("the first message must have role 'user'")
        if self.messages[-1].role != "user":
            raise ValueError("the last message must have role 'user' (assistant prefill is not supported)")
        return self

    def system_text(self) -> str:
        if self.system is None:
            return ""
        if isinstance(self.system, str):
            return self.system
        return "".join(b.text for b in self.system)

    def system_wire(self) -> str | list[dict[str, Any]]:
        """System prompt as sent upstream: blocks kept when they carry cache_control."""
        if self.system is None or isinstance(self.system, str):
            return self.system or ""
        if any(b.cache_control for b in self.system):
            return [b.model_dump(exclude_none=True) for b in self.system]
        return self.system_text()

    def merged_output_config(self) -> dict[str, Any] | None:
        cfg = dict(self.output_config or {})
        if self.effort and "effort" not in cfg:
            cfg["effort"] = self.effort
        return cfg or None

    def model_settings(self) -> dict[str, Any]:
        """Everything besides model/messages/system/max_tokens that changes the output."""
        out: dict[str, Any] = {}
        if self.tools:
            out["tools"] = [t.model_dump(exclude_none=True) for t in self.tools]
        for name in ("tool_choice", "thinking", "temperature", "top_p", "top_k"):
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        cfg = self.merged_output_config()
        if cfg:
            out["output_config"] = cfg
        return out

    def is_text_only(self) -> bool:
        return not self.tools and all(m.is_text_only() for m in self.messages)

    def fingerprint(self) -> str:
        """Stable hash of everything that affects the model output.

        Normalised (string and block content forms hash the same, keys sorted) so
        semantically identical requests from different SDKs share a cache entry.
        ``stream`` and ``metadata`` are excluded: they do not change the output.
        """
        canonical: dict[str, Any] = {
            "model": self.model,
            "system": self.system_text(),
            "messages": [
                {"role": m.role, "content": m.text() if m.is_text_only() else m.wire()["content"]}
                for m in self.messages
            ],
            "max_tokens": self.max_tokens,
            "stop_sequences": self.stop_sequences or [],
            "effort": (self.merged_output_config() or {}).get("effort"),
        }
        settings = self.model_settings()
        if set(settings.get("output_config", {})) <= {"effort"}:
            settings.pop("output_config", None)  # effort is already in the key above
        # Only present when used, so text-only requests keep the same cache key as before.
        if settings:
            canonical["settings"] = settings
        raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def estimated_input_tokens(self) -> int:
        """Cheap pre-flight estimate (~4 chars/token) used for budget reservation.

        Deliberately conservative; the reservation is reconciled with the provider's
        real usage after the call.
        """
        chars, images = len(self.system_text()), 0
        for m in self.messages:
            c, i = m.estimate_chars()
            chars += c
            images += i
        if self.tools:
            chars += len(json.dumps([t.model_dump(exclude_none=True) for t in self.tools]))
        return chars // 4 + 8 * len(self.messages) + 16 + IMAGE_TOKENS_ESTIMATE * images


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_input_tokens
            + self.cache_creation_input_tokens
        )


class GatewayInfo(BaseModel):
    alias: str
    provider: str
    cache: CacheResult
    attempts: int
    cost_usd: float
    latency_ms: float
    provider_latency_ms: float
    request_id: str


class ResponseBlock(BaseModel):
    """A content block in a response: text, tool_use, thinking... passed through as the model sent it."""

    model_config = ConfigDict(extra="allow")
    type: str


class MessagesResponse(BaseModel):
    id: str
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    model: str
    content: list[ResponseBlock]
    stop_reason: str | None
    usage: Usage
    gateway: GatewayInfo


# ----------------------------------------------------------------------- tenants


@dataclass(frozen=True)
class Tenant:
    tenant_id: str
    team: str
    role: Literal["member", "admin"] = "member"
    rpm: int | None = None
    daily_token_budget: int | None = None
    monthly_usd_budget: float | None = None


# ------------------------------------------------------------------------- usage


@dataclass
class UsageEvent:
    request_id: str
    tenant_id: str
    team: str
    alias: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float
    latency_ms: float
    cache: str
    status: str
    ts: datetime = field(default_factory=lambda: datetime.now().astimezone())


# ------------------------------------------------------------------------ errors


class GatewayError(Exception):
    """Errors that map directly to an HTTP response with an Anthropic-style body."""

    status_code = 500
    error_type = "api_error"

    def __init__(
        self, message: str, *, headers: dict[str, str] | None = None, status_code: int | None = None
    ) -> None:
        super().__init__(message)
        self.message = message
        self.headers = headers or {}
        if status_code is not None:
            self.status_code = status_code


class InvalidRequest(GatewayError):
    status_code = 400
    error_type = "invalid_request_error"


class AuthError(GatewayError):
    status_code = 401
    error_type = "authentication_error"


class PermissionDenied(GatewayError):
    status_code = 403
    error_type = "permission_error"


class RateLimited(GatewayError):
    status_code = 429
    error_type = "rate_limit_error"


class BudgetExceeded(GatewayError):
    """402: the tenant's spend/token budget is exhausted until the window resets.

    Not 429: SDKs (including Anthropic's) auto-retry 429s, which would hammer the
    gateway for hours until the budget window rolls over. Not 403: the credentials
    are valid. 402 is non-retryable by default and tells the caller "this is a
    billing/quota decision", which is exactly the semantics.
    """

    status_code = 402
    error_type = "budget_exceeded_error"


class UpstreamUnavailable(GatewayError):
    """All providers for the alias failed or are circuit-open."""

    status_code = 503
    error_type = "overloaded_error"


class UpstreamError(GatewayError):
    """A provider rejected the request with a non-retryable client error (the
    provider's 4xx status is passed through, e.g. 400 for an invalid request)."""

    status_code = 502
    error_type = "api_error"
