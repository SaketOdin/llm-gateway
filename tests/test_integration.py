"""Integration tests against real Redis and Postgres.

Skipped unless GW_INTEGRATION=1 (CI starts both as service containers; locally run
`docker compose up -d redis postgres` first). They prove the properties that the
in-memory adapters cannot: atomicity across concurrent callers and shared state
across gateway replicas.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from redis.asyncio import BlockingConnectionPool, Redis

from app.cache import CachedCompletion, RedisKVCache, RedisSemanticIndex, ResponseCache
from app.domain import MessagesRequest, UsageEvent
from app.embeddings import HashingEmbedder
from app.quotas import BudgetLimits, BudgetManager, RedisBudgetStore, RedisTokenBucket
from app.usage import PostgresUsageStore

pytestmark = pytest.mark.skipif(os.getenv("GW_INTEGRATION") != "1", reason="set GW_INTEGRATION=1 to run")

REDIS_URL = os.getenv("GW_REDIS_URL", "redis://localhost:6379/0")
DATABASE_URL = os.getenv("GW_DATABASE_URL", "postgresql://gateway:gateway@localhost:5432/gateway")


def uid() -> str:
    return uuid.uuid4().hex[:10]


def single_turn(text: str) -> MessagesRequest:
    return MessagesRequest.model_validate(
        {"model": "smart", "max_tokens": 50, "messages": [{"role": "user", "content": text}]}
    )


def _redis() -> Redis:
    # Same pool type as production (app/container.py): wait for a connection, don't error.
    return Redis(connection_pool=BlockingConnectionPool.from_url(REDIS_URL, max_connections=20))


async def test_redis_token_bucket_is_atomic_under_concurrency() -> None:
    redis = _redis()
    bucket = RedisTokenBucket(redis)
    key = f"t-{uid()}"
    results = await asyncio.gather(*[bucket.allow(key, per_minute=50) for _ in range(200)])
    assert sum(1 for ok, _ in results if ok) == 50  # exactly capacity, no races
    await redis.aclose()


async def test_redis_budget_never_overspends_under_concurrency() -> None:
    redis = _redis()
    budgets = BudgetManager(RedisBudgetStore(redis))
    tenant = f"t-{uid()}"
    limits = BudgetLimits(daily_tokens=1_000, monthly_usd=0)
    decisions = await asyncio.gather(*[budgets.reserve(tenant, 100, 0.0, limits) for _ in range(50)])
    assert sum(d.allowed for d in decisions) == 10
    tokens, _ = await budgets.current(tenant)
    assert tokens == 1_000
    first = next(d.reservation for d in decisions if d.reservation)
    await budgets.reconcile(first, actual_tokens=40, actual_cost_usd=0.0)
    assert (await budgets.current(tenant))[0] == 940
    await redis.aclose()


async def test_cache_is_shared_across_replicas_via_redis() -> None:
    def replica(redis: Redis) -> ResponseCache:
        return ResponseCache(RedisKVCache(redis), RedisSemanticIndex(redis), HashingEmbedder(256))

    r1, r2 = _redis(), _redis()
    tenant = f"t-{uid()}"
    req = single_turn("How do I rotate keys?")
    await replica(r1).store(tenant, req, CachedCompletion("answer", "claude-opus-5-5", "p", "end_turn", 1, 1))
    result, hit, _ = await replica(r2).lookup(tenant, req)
    assert result == "exact" and hit is not None and hit.text == "answer"
    near = single_turn("how do i rotate keys")
    assert (await replica(r2).lookup(tenant, near))[0] == "semantic"
    assert (await replica(r2).lookup(f"other-{tenant}", req))[0] == "miss"
    await r1.aclose()
    await r2.aclose()


async def test_postgres_usage_store_aggregates() -> None:
    store = PostgresUsageStore(DATABASE_URL)
    await store.start()
    tenant = f"t-{uid()}"
    now = datetime.now(UTC)

    def event(model: str, cost: float, cache: str = "miss") -> UsageEvent:
        return UsageEvent(request_id=uid(), tenant_id=tenant, team="x", alias="smart", model=model,
                          provider="p", input_tokens=10, output_tokens=5, cache_read_tokens=0,
                          cache_write_tokens=0, cost_usd=cost, latency_ms=12.0, cache=cache, status="ok",
                          ts=now)

    await store.write_batch([event("claude-opus-5-5", 0.01), event("claude-opus-5-5", 0.0, "exact"),
                             event("claude-haiku-5-5", 0.001)])
    report = (await store.aggregate(tenant, now - timedelta(minutes=1), now + timedelta(minutes=1))).to_dict()
    assert report["totals"]["requests"] == 3
    assert report["totals"]["cache_hits"] == 1
    assert report["totals"]["cost_usd"] == pytest.approx(0.011)
    assert await store.ping()
    await store.close()
