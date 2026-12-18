"""Rate limiting, budget reservation/reconciliation and cost calculation."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from app.domain import Tenant, Usage
from app.pricing import cost_usd, estimate_cost_usd
from app.quotas import BudgetLimits, BudgetManager, MemoryBudgetStore, MemoryTokenBucket
from tests.conftest import ScriptedProvider, body

# ------------------------------------------------------------------ pricing


def test_cost_uses_per_million_prices() -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost_usd("claude-opus-5-5", usage) == pytest.approx(24.0)
    assert cost_usd("claude-sonnet-5-5", usage) == pytest.approx(12.0)
    assert cost_usd("claude-haiku-5-5", usage) == pytest.approx(0.60)


def test_cache_reads_are_cheaper_and_platform_prefixes_are_stripped() -> None:
    cached = Usage(cache_read_input_tokens=1_000_000)
    assert cost_usd("claude-opus-5-5", cached) == pytest.approx(0.20)
    assert cost_usd("anthropic.claude-opus-5-5", Usage(input_tokens=1_000_000)) == pytest.approx(4.0)


def test_unknown_model_is_never_free() -> None:
    assert cost_usd("some-new-model", Usage(output_tokens=1000)) > 0


def test_estimate_is_worst_case_on_max_tokens() -> None:
    assert estimate_cost_usd("claude-haiku-5-5", 1000, 1000) == pytest.approx(0.0006)


# ------------------------------------------------------------------ rate limit


async def test_token_bucket_allows_burst_then_limits_with_retry_after() -> None:
    bucket = MemoryTokenBucket()
    results = [await bucket.allow("t", per_minute=3) for _ in range(4)]
    assert [r[0] for r in results] == [True, True, True, False]
    assert 0 < results[-1][1] <= 20.0  # one token refills every 20 s


def test_rate_limit_returns_429_with_retry_after(
    client_factory: Callable[..., TestClient],
) -> None:
    client = client_factory(providers={"p1": ScriptedProvider("p1"), "p2": ScriptedProvider("p2")})
    container = client.app.state.container  # type: ignore[attr-defined]
    container.keys.add("tiny", Tenant("tiny", "t", rpm=2))
    h = {"x-api-key": "tiny", "Cache-Control": "no-store"}
    assert client.post("/v1/messages", headers=h, json=body()).status_code == 200
    assert client.post("/v1/messages", headers=h, json=body()).status_code == 200
    resp = client.post("/v1/messages", headers=h, json=body())
    assert resp.status_code == 429
    assert int(resp.headers["retry-after"]) >= 1
    assert resp.json()["error"]["type"] == "rate_limit_error"


# ------------------------------------------------------------------ budgets


async def test_budget_reserve_then_reconcile_to_actual() -> None:
    budgets = BudgetManager(MemoryBudgetStore())
    limits = BudgetLimits(daily_tokens=10_000, monthly_usd=1.0)
    decision = await budgets.reserve("t", 5_000, 0.50, limits)
    assert decision.allowed and decision.reservation is not None
    assert await budgets.current("t") == (5_000, pytest.approx(0.50))
    await budgets.reconcile(decision.reservation, actual_tokens=1_200, actual_cost_usd=0.012)
    assert await budgets.current("t") == (1_200, pytest.approx(0.012))


async def test_budget_rejects_when_reservation_would_exceed_token_limit() -> None:
    budgets = BudgetManager(MemoryBudgetStore())
    limits = BudgetLimits(daily_tokens=1_000, monthly_usd=0)
    assert (await budgets.reserve("t", 800, 0.0, limits)).allowed
    decision = await budgets.reserve("t", 300, 0.0, limits)
    assert not decision.allowed and decision.reason == "daily_tokens"
    assert 0 < decision.retry_after_s <= 86_400


async def test_budget_rejects_on_monthly_dollars() -> None:
    budgets = BudgetManager(MemoryBudgetStore())
    decision = await budgets.reserve("t", 10, 2.0, BudgetLimits(daily_tokens=0, monthly_usd=1.0))
    assert not decision.allowed and decision.reason == "monthly_usd"


def test_budget_exhausted_returns_402_before_calling_provider(
    client_factory: Callable[..., TestClient],
) -> None:
    p1 = ScriptedProvider("p1")
    client = client_factory(providers={"p1": p1, "p2": ScriptedProvider("p2")})
    container = client.app.state.container  # type: ignore[attr-defined]
    # $0.01/month: an Opus request with max_tokens=1000 reserves >= $0.02 worst case.
    container.keys.add("poor", Tenant("poor", "t", monthly_usd_budget=0.01))
    resp = client.post("/v1/messages", headers={"x-api-key": "poor"}, json=body(max_tokens=1000))
    assert resp.status_code == 402
    assert resp.json()["error"]["type"] == "budget_exceeded_error"
    assert "retry-after" in resp.headers
    assert not p1.calls


def test_budget_is_reconciled_with_actual_usage_after_call(
    client_factory: Callable[..., TestClient],
) -> None:
    client = client_factory(providers={"p1": ScriptedProvider("p1"), "p2": ScriptedProvider("p2")})
    client.post("/v1/messages", headers={"x-api-key": "key-admin-acme"}, json=body(max_tokens=4000))
    usage = client.get("/v1/usage", headers={"x-api-key": "key-admin-acme"}).json()
    # Reserved ~4000+ tokens up front; reconciled down to the scripted 100 in + 50 out.
    assert usage["budget"]["tokens_used_today"] == 150
    assert usage["budget"]["usd_used_this_month"] == pytest.approx(0.0014)

