"""The Claude adapter's request shape and error mapping, against a stub SDK client
(no network). Verifies we never send sampling params / budget_tokens, forward
effort via output_config, opt into the refusal fallback only where supported,
and classify SDK exceptions correctly for the retry/breaker logic."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from app.providers.base import ProviderError, ProviderRequest, StreamEnd, TextDelta
from app.providers.claude import ClaudeProvider, _map_error


class StubMessages:
    def __init__(self, error: Exception | None = None) -> None:
        self.kwargs: dict[str, Any] = {}
        self.error = error

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return SimpleNamespace(
            id="msg_1", model=kwargs["model"], stop_reason="end_turn",
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="hi")],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=None,
                                  cache_creation_input_tokens=0),
        )

    def stream(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return StubStream(kwargs["model"])


class StubStream:
    def __init__(self, model: str) -> None:
        self.model = model

    async def __aenter__(self) -> StubStream:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def __aiter__(self) -> Any:
        async def gen() -> Any:
            yield SimpleNamespace(type="message_start")
            yield SimpleNamespace(type="text", text="Hel")
            yield SimpleNamespace(type="text", text="lo")
        return gen()

    async def get_final_message(self) -> Any:
        return SimpleNamespace(id="msg_s", model=self.model, stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=3, output_tokens=2))


def stub_client(error: Exception | None = None) -> Any:
    messages = StubMessages(error)
    beta_messages = StubMessages(error)
    return SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=beta_messages))


def preq(model: str = "claude-haiku-5-5", **kwargs: Any) -> ProviderRequest:
    return ProviderRequest(model=model, system="be brief", messages=[{"role": "user", "content": "hi"}],
                           max_tokens=100, **kwargs)


async def test_request_shape_has_no_sampling_params_and_forwards_effort() -> None:
    client = stub_client()
    provider = ClaudeProvider("anthropic", client, "anthropic", refusal_fallback=True)
    resp = await provider.complete(preq(effort="low"))
    sent = client.messages.kwargs
    assert sent["output_config"] == {"effort": "low"}
    assert sent["system"] == "be brief"
    for forbidden in ("temperature", "top_p", "top_k", "thinking", "betas", "fallbacks"):
        assert forbidden not in sent
    assert resp.text == "hi" and resp.usage.input_tokens == 10  # thinking block ignored


async def test_first_party_opus_opts_into_server_side_refusal_fallback() -> None:
    client = stub_client()
    provider = ClaudeProvider("anthropic", client, "anthropic", refusal_fallback=True)
    await provider.complete(preq(model="claude-opus-5-5"))
    assert client.beta.messages.kwargs["fallbacks"] == "default"
    assert client.beta.messages.kwargs["betas"] == ["server-side-fallback-2026-07-01"]


async def test_bedrock_never_sends_fallbacks() -> None:
    client = stub_client()
    provider = ClaudeProvider("bedrock", client, "bedrock", refusal_fallback=True)
    await provider.complete(preq(model="anthropic.claude-opus-5-5"))
    assert "fallbacks" not in client.messages.kwargs
    assert client.messages.kwargs["model"] == "anthropic.claude-opus-5-5"


async def test_stream_yields_text_deltas_then_final_usage() -> None:
    provider = ClaudeProvider("anthropic", stub_client(), "anthropic")
    events = [e async for e in provider.stream(preq())]
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Hel", "lo"]
    end = events[-1]
    assert isinstance(end, StreamEnd) and end.usage.output_tokens == 2


def _status_error(cls: type[anthropic.APIStatusError], status: int, headers: dict[str, str] | None = None):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, headers=headers or {}, request=request)
    return cls("err", response=response, body=None)


@pytest.mark.parametrize(
    ("exc", "status", "retryable"),
    [
        (lambda: _status_error(anthropic.RateLimitError, 429, {"retry-after": "7"}), 429, True),
        (lambda: _status_error(anthropic.InternalServerError, 500), 500, True),
        (lambda: _status_error(anthropic.APIStatusError, 529), 529, True),
        (lambda: _status_error(anthropic.BadRequestError, 400), 400, False),
        (lambda: _status_error(anthropic.AuthenticationError, 401), 401, False),
        (lambda: anthropic.APITimeoutError(httpx2.Request("POST", "https://x")), None, True),
    ],
)
def test_sdk_errors_map_to_retryable_classification(exc: Any, status: int | None, retryable: bool) -> None:
    err = _map_error(exc(), "anthropic")
    assert err.status == status and err.retryable is retryable


def test_retry_after_header_is_parsed() -> None:
    err = _map_error(_status_error(anthropic.RateLimitError, 429, {"retry-after": "7"}), "anthropic")
    assert err.retry_after == 7.0


async def test_complete_raises_provider_error() -> None:
    provider = ClaudeProvider("anthropic", stub_client(_status_error(anthropic.RateLimitError, 429)),
                              "anthropic")
    with pytest.raises(ProviderError) as exc:
        await provider.complete(preq())
    assert exc.value.retryable and exc.value.status == 429
