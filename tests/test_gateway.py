"""Routing, retries, circuit breaking, failover and streaming - through the real
Gateway pipeline with scripted providers."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from app.cache import CacheDirectives
from app.container import Container
from app.domain import InvalidRequest, MessagesRequest, UpstreamError, UpstreamUnavailable
from app.providers.base import ProviderError
from app.reliability import BreakerState
from app.routing import default_table
from tests.conftest import ScriptedProvider, body, ctx, make_settings

NO_CACHE = CacheDirectives(read=False, write=False)


def req(**kwargs: Any) -> MessagesRequest:
    return MessagesRequest.model_validate(body(**kwargs))


def rate_limited(retry_after: float | None = None) -> ProviderError:
    return ProviderError("429", status=429, retryable=True, retry_after=retry_after)


def server_error(status: int = 503) -> ProviderError:
    return ProviderError(str(status), status=status, retryable=True)


@pytest.fixture
def gw(container_factory: Callable[..., Container], scripted: tuple[ScriptedProvider, ScriptedProvider]):
    p1, p2 = scripted
    container = container_factory(providers={"p1": p1, "p2": p2})
    return container.gateway, p1, p2


# ------------------------------------------------------------------ routing


def test_default_aliases_map_to_current_models() -> None:
    table = default_table(make_settings())
    assert table.resolve("smart")[0].model == "claude-opus-5-5"
    assert table.resolve("balanced")[0].model == "claude-sonnet-5-5"
    assert table.resolve("fast")[0].model == "claude-haiku-5-5"
    assert table.resolve("claude-opus-5-5") == table.resolve("smart")  # concrete id is routable


def test_live_table_orders_anthropic_then_bedrock_then_vertex() -> None:
    table = default_table(make_settings(provider_mode="live", bedrock_enabled=True, vertex_enabled=True,
                                        vertex_project_id="proj"))
    chain = table.resolve("smart")
    assert [(t.provider, t.model) for t in chain] == [
        ("anthropic", "claude-opus-5-5"),
        ("bedrock", "anthropic.claude-opus-5-5"),
        ("vertex", "claude-opus-5-5"),
    ]


async def test_alias_resolves_to_concrete_model(gw) -> None:
    gateway, p1, _ = gw
    resp = await gateway.complete(ctx(directives=NO_CACHE), req(model="fast"))
    assert p1.calls[0].model == "claude-haiku-5-5"
    assert resp.model == "claude-haiku-5-5"
    assert resp.gateway.alias == "fast" and resp.gateway.provider == "p1"


async def test_unknown_alias_is_rejected(gw) -> None:
    gateway, _, _ = gw
    with pytest.raises(InvalidRequest):
        await gateway.complete(ctx(), req(model="gpt-unknown"))


# ------------------------------------------------------------------ retries


async def test_retries_on_429_then_succeeds_on_same_provider(gw) -> None:
    gateway, p1, p2 = gw
    p1.outcomes = [rate_limited(retry_after=0.01)]
    resp = await gateway.complete(ctx(directives=NO_CACHE), req())
    assert len(p1.calls) == 2 and not p2.calls
    assert resp.gateway.attempts == 2 and resp.gateway.provider == "p1"


async def test_retries_on_5xx(gw) -> None:
    gateway, p1, _ = gw
    p1.outcomes = [server_error(529)]
    resp = await gateway.complete(ctx(directives=NO_CACHE), req())
    assert resp.gateway.attempts == 2


async def test_does_not_retry_or_fail_over_on_400(gw) -> None:
    gateway, p1, p2 = gw
    p1.outcomes = [ProviderError("bad", status=400, retryable=False)]
    with pytest.raises(UpstreamError) as exc:
        await gateway.complete(ctx(directives=NO_CACHE), req())
    assert exc.value.status_code == 400
    assert len(p1.calls) == 1 and not p2.calls
    assert gateway.breakers["p1"].state is BreakerState.CLOSED


async def test_backoff_sleeps_are_jittered_and_honour_retry_after(gw) -> None:
    gateway, p1, _ = gw
    sleeps: list[float] = []

    async def record(s: float) -> None:
        sleeps.append(s)

    gateway._sleep = record
    p1.outcomes = [rate_limited(retry_after=0.5)]
    await gateway.complete(ctx(directives=NO_CACHE), req())
    assert sleeps == [0.5]


# ------------------------------------------------------------------ failover


async def test_fails_over_to_next_provider_in_order(gw) -> None:
    gateway, p1, p2 = gw
    p1.outcomes = [server_error(), server_error()]  # both attempts on p1 fail
    resp = await gateway.complete(ctx(directives=NO_CACHE), req())
    assert len(p1.calls) == 2 and len(p2.calls) == 1
    assert resp.gateway.provider == "p2" and resp.gateway.attempts == 3


async def test_long_retry_after_fails_over_immediately(gw) -> None:
    gateway, p1, p2 = gw
    p1.outcomes = [rate_limited(retry_after=60)]
    resp = await gateway.complete(ctx(directives=NO_CACHE), req())
    assert len(p1.calls) == 1 and resp.gateway.provider == "p2"


async def test_auth_error_on_provider_fails_over_without_retry(gw) -> None:
    gateway, p1, p2 = gw
    p1.outcomes = [ProviderError("forbidden", status=403, retryable=False)]
    resp = await gateway.complete(ctx(directives=NO_CACHE), req())
    assert len(p1.calls) == 1 and resp.gateway.provider == "p2"


async def test_all_providers_failing_returns_503(gw) -> None:
    gateway, p1, p2 = gw
    p1.outcomes = [server_error()] * 2
    p2.outcomes = [server_error()] * 2
    with pytest.raises(UpstreamUnavailable):
        await gateway.complete(ctx(directives=NO_CACHE), req())


async def test_open_breaker_skips_provider_entirely(gw) -> None:
    gateway, p1, p2 = gw
    threshold = gateway.settings.breaker_failure_threshold
    p1.outcomes = [server_error()] * threshold
    for _ in range(threshold):
        await gateway.complete(ctx(directives=NO_CACHE), req())  # p1 fails, p2 serves
    assert gateway.breakers["p1"].state is BreakerState.OPEN
    calls_before = len(p1.calls)
    resp = await gateway.complete(ctx(directives=NO_CACHE), req())
    assert len(p1.calls) == calls_before  # not even attempted
    assert resp.gateway.provider == "p2" and resp.gateway.attempts == 1


async def test_failed_request_releases_budget_reservation(gw) -> None:
    gateway, p1, p2 = gw
    p1.outcomes = [server_error()] * 2
    p2.outcomes = [server_error()] * 2
    with pytest.raises(UpstreamUnavailable):
        await gateway.complete(ctx(directives=NO_CACHE), req())
    assert await gateway.budgets.current("acme") == (0, 0.0)


# ------------------------------------------------------------------ streaming


def parse_sse(chunks: list[bytes]) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in b"".join(chunks).decode().strip().split("\n\n"):
        lines = block.split("\n")
        events.append((lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))))
    return events


async def collect(iterator) -> list[bytes]:
    return [chunk async for chunk in iterator]


async def test_stream_passes_through_deltas_and_accounts_usage_at_end(gw) -> None:
    gateway, p1, _ = gw
    p1.text = "one two three"
    events = parse_sse(await collect(await gateway.stream(ctx(directives=NO_CACHE), req(stream=True))))
    names = [e[0] for e in events]
    assert names[0] == "message_start" and names[-1] == "message_stop"
    text = "".join(e[1]["delta"]["text"] for e in events if e[0] == "content_block_delta")
    assert text == "one two three"
    final = next(e[1] for e in events if e[0] == "message_delta")
    assert final["usage"]["input_tokens"] == 100 and final["usage"]["output_tokens"] == 50
    # Opus: 100 * $4/M + 50 * $20/M
    assert final["gateway"]["cost_usd"] == pytest.approx(0.0014)
    await gateway.recorder.flush()
    event = gateway.recorder.store.events[-1]  # type: ignore[attr-defined]
    assert event.output_tokens == 50 and event.status == "ok"
    assert await gateway.budgets.current("acme") == (150, pytest.approx(0.0014))


async def test_stream_fails_over_before_first_byte(gw) -> None:
    gateway, p1, p2 = gw
    p1.outcomes = [server_error(), server_error()]
    events = parse_sse(await collect(await gateway.stream(ctx(directives=NO_CACHE), req(stream=True))))
    assert next(e[1] for e in events if e[0] == "message_delta")["gateway"]["provider"] == "p2"


async def test_stream_is_not_retried_after_bytes_are_sent(gw) -> None:
    gateway, p1, p2 = gw
    p1.text = "partial answer here"
    p1.outcomes = ["fail_mid_stream"]
    events = parse_sse(await collect(await gateway.stream(ctx(directives=NO_CACHE), req(stream=True))))
    names = [e[0] for e in events]
    assert "error" in names and "message_stop" not in names
    assert not p2.calls  # no failover once the client has bytes
    await gateway.recorder.flush()
    assert gateway.recorder.store.events[-1].status == "partial"  # type: ignore[attr-defined]


async def test_stream_failure_before_first_byte_raises_http_error(gw) -> None:
    gateway, p1, p2 = gw
    p1.outcomes = [server_error()] * 2
    p2.outcomes = [server_error()] * 2
    with pytest.raises(UpstreamUnavailable):
        await gateway.stream(ctx(directives=NO_CACHE), req(stream=True))


async def test_client_leaving_after_the_first_chunk_releases_the_reservation(gw) -> None:
    gateway, p1, _ = gw
    p1.text = "one two three"
    r = req(stream=True)
    stream = await gateway.stream(ctx(directives=NO_CACHE), r)
    assert (await gateway.budgets.current("acme"))[0] >= r.max_tokens  # worst case is reserved
    await stream.__anext__()
    await stream.aclose()
    assert (await gateway.budgets.current("acme"))[0] < r.max_tokens  # only the estimate is billed
