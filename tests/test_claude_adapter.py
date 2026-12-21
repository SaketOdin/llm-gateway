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

from app.providers.base import BlockDelta, BlockStart, BlockStop, ProviderError, ProviderRequest, StreamEnd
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
            # Raw events plus the SDK's convenience "text" events, which must not be double-counted.
            yield SimpleNamespace(type="message_start")
            yield SimpleNamespace(type="content_block_start", index=0,
                                  content_block=SimpleNamespace(type="text", text=""))
            yield SimpleNamespace(type="content_block_delta", index=0,
                                  delta=SimpleNamespace(type="text_delta", text="Hel"))
            yield SimpleNamespace(type="text", text="Hel")
            yield SimpleNamespace(type="content_block_delta", index=0,
                                  delta=SimpleNamespace(type="text_delta", text="lo"))
            yield SimpleNamespace(type="text", text="lo")
            yield SimpleNamespace(type="content_block_stop", index=0)
            yield SimpleNamespace(type="content_block_start", index=1,
                                  content_block=SimpleNamespace(type="tool_use", id="t1", name="lookup",
                                                                input={}))
            yield SimpleNamespace(type="content_block_delta", index=1,
                                  delta=SimpleNamespace(type="input_json_delta", partial_json='{"q":1}'))
            yield SimpleNamespace(type="content_block_stop", index=1)
        return gen()

    async def get_final_message(self) -> Any:
        return SimpleNamespace(id="msg_s", model=self.model, stop_reason="tool_use",
                               usage=SimpleNamespace(input_tokens=3, output_tokens=2),
                               content=[SimpleNamespace(type="text", text="Hello"),
                                        SimpleNamespace(type="tool_use", id="t1", name="lookup",
                                                        input={"q": 1})])


def stub_client(error: Exception | None = None) -> Any:
    messages = StubMessages(error)
    beta_messages = StubMessages(error)
    return SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=beta_messages))


def preq(model: str = "claude-haiku-5-5", **kwargs: Any) -> ProviderRequest:
    return ProviderRequest(model=model, system="be brief", messages=[{"role": "user", "content": "hi"}],
                           max_tokens=100, **kwargs)


async def test_request_shape_adds_nothing_and_forwards_effort() -> None:
    client = stub_client()
    provider = ClaudeProvider("anthropic", client, "anthropic", refusal_fallback=True)
    resp = await provider.complete(preq(effort="low"))
    sent = client.messages.kwargs
    assert sent["output_config"] == {"effort": "low"}
    assert sent["system"] == "be brief"
    for absent in ("temperature", "top_p", "top_k", "thinking", "betas", "fallbacks", "tools"):
        assert absent not in sent  # nothing the caller did not send
    assert resp.text == "hi" and resp.usage.input_tokens == 10
    assert [b["type"] for b in resp.blocks()] == ["thinking", "text"]  # every block kept


async def test_caller_settings_and_tools_are_forwarded() -> None:
    client = stub_client()
    provider = ClaudeProvider("anthropic", client, "anthropic")
    tools = [{"name": "lookup", "input_schema": {"type": "object"}}]
    await provider.complete(preq(effort="high", settings={
        "tools": tools, "tool_choice": {"type": "auto"}, "thinking": {"type": "adaptive"},
        "output_config": {"format": {"type": "json_schema", "schema": {}}}, "temperature": 0.5}))
    sent = client.messages.kwargs
    assert sent["tools"] == tools and sent["tool_choice"] == {"type": "auto"}
    assert sent["thinking"] == {"type": "adaptive"} and sent["temperature"] == 0.5
    assert sent["output_config"] == {"format": {"type": "json_schema", "schema": {}}, "effort": "high"}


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


async def test_stream_relays_block_events_then_final_usage() -> None:
    provider = ClaudeProvider("anthropic", stub_client(), "anthropic")
    events = [e async for e in provider.stream(preq())]
    texts = [e.delta["text"] for e in events if isinstance(e, BlockDelta) and e.delta["type"] == "text_delta"]
    assert texts == ["Hel", "lo"]  # convenience events not duplicated
    starts = [e.block["type"] for e in events if isinstance(e, BlockStart)]
    assert starts == ["text", "tool_use"]
    assert sum(isinstance(e, BlockStop) for e in events) == 2
    end = events[-1]
    assert isinstance(end, StreamEnd) and end.usage.output_tokens == 2
    assert end.stop_reason == "tool_use" and end.content[1]["input"] == {"q": 1}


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
