"""Usage/cost event store and the asynchronous batched recorder.

Every completed request (including cache hits, at $0) produces a ``UsageEvent``.
Writing it synchronously to Postgres would add a DB round trip to every request's
latency, so ``UsageRecorder`` buffers events in memory and flushes them in batches
(every ``flush_interval_s`` or ``batch_size`` events).

Trade-off: a hard crash can lose at most one flush interval of *usage analytics*.
Budget enforcement does not depend on this store (it uses Redis counters), so
spend control stays correct. If usage records were billing-grade, the fix is an
outbox (Redis Stream / Kafka) with at-least-once delivery - see ARCHITECTURE.md.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

import structlog

from app.domain import UsageEvent

log = structlog.get_logger()


@dataclass
class ModelUsage:
    model: str
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cache_hits: int = 0
    total_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "cache_hits": self.cache_hits,
            "avg_latency_ms": round(self.total_latency_ms / self.requests, 2) if self.requests else 0.0,
        }


@dataclass
class UsageReport:
    tenant: str
    start: datetime
    end: datetime
    by_model: list[ModelUsage] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        requests = sum(m.requests for m in self.by_model)
        hits = sum(m.cache_hits for m in self.by_model)
        return {
            "tenant": self.tenant,
            "from": self.start.isoformat(),
            "to": self.end.isoformat(),
            "totals": {
                "requests": requests,
                "input_tokens": sum(m.input_tokens for m in self.by_model),
                "output_tokens": sum(m.output_tokens for m in self.by_model),
                "cost_usd": round(sum(m.cost_usd for m in self.by_model), 6),
                "cache_hits": hits,
                "cache_hit_ratio": round(hits / requests, 4) if requests else 0.0,
            },
            "by_model": [m.to_dict() for m in sorted(self.by_model, key=lambda m: -m.cost_usd)],
        }


class UsageStore(Protocol):
    async def start(self) -> None: ...
    async def close(self) -> None: ...
    async def write_batch(self, events: list[UsageEvent]) -> None: ...
    async def aggregate(self, tenant: str, start: datetime, end: datetime) -> UsageReport: ...
    async def ping(self) -> bool: ...


class MemoryUsageStore:
    def __init__(self) -> None:
        self.events: list[UsageEvent] = []

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def write_batch(self, events: list[UsageEvent]) -> None:
        self.events.extend(events)

    async def aggregate(self, tenant: str, start: datetime, end: datetime) -> UsageReport:
        by_model: dict[str, ModelUsage] = {}
        for e in self.events:
            if e.tenant_id != tenant or not (start <= e.ts < end):
                continue
            m = by_model.setdefault(e.model, ModelUsage(e.model))
            m.requests += 1
            m.input_tokens += e.input_tokens
            m.output_tokens += e.output_tokens
            m.cost_usd += e.cost_usd
            m.cache_hits += e.cache != "miss" and e.cache != "bypass"
            m.total_latency_ms += e.latency_ms
        return UsageReport(tenant, start, end, list(by_model.values()))

    async def ping(self) -> bool:
        return True


MIGRATION = Path(__file__).resolve().parents[1] / "migrations" / "001_usage_events.sql"


class PostgresUsageStore:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self._pool: Any = None

    async def start(self) -> None:
        import asyncpg

        self._pool = await asyncpg.create_pool(self._dsn, min_size=1, max_size=10)
        async with self._pool.acquire() as conn:
            # Advisory lock: replicas starting together must not race the DDL.
            await conn.execute("SELECT pg_advisory_lock(727274)")
            try:
                await conn.execute(MIGRATION.read_text())
            finally:
                await conn.execute("SELECT pg_advisory_unlock(727274)")

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()

    async def write_batch(self, events: list[UsageEvent]) -> None:
        rows = [
            (e.request_id, e.tenant_id, e.team, e.alias, e.model, e.provider, e.input_tokens,
             e.output_tokens, e.cache_read_tokens, e.cache_write_tokens, Decimal(str(e.cost_usd)),
             e.latency_ms, e.cache, e.status, e.ts)
            for e in events
        ]
        async with self._pool.acquire() as conn:
            await conn.executemany(
                """INSERT INTO usage_events (request_id, tenant_id, team, alias, model, provider,
                   input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, cost_usd,
                   latency_ms, cache, status, ts)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)""",
                rows,
            )

    async def aggregate(self, tenant: str, start: datetime, end: datetime) -> UsageReport:
        async with self._pool.acquire() as conn:
            records = await conn.fetch(
                """SELECT model, count(*) AS requests, sum(input_tokens) AS input_tokens,
                          sum(output_tokens) AS output_tokens, sum(cost_usd)::float8 AS cost_usd,
                          count(*) FILTER (WHERE cache IN ('exact', 'semantic')) AS cache_hits,
                          sum(latency_ms)::float8 AS total_latency_ms
                   FROM usage_events
                   WHERE tenant_id = $1 AND ts >= $2 AND ts < $3
                   GROUP BY model""",
                tenant, start, end,
            )
        return UsageReport(
            tenant, start, end,
            [ModelUsage(r["model"], r["requests"], r["input_tokens"], r["output_tokens"],
                        r["cost_usd"], r["cache_hits"], r["total_latency_ms"]) for r in records],
        )

    async def ping(self) -> bool:
        try:
            async with self._pool.acquire() as conn:
                return bool(await conn.fetchval("SELECT 1") == 1)
        except Exception:
            return False


class UsageRecorder:
    """Non-blocking, batched writer in front of a ``UsageStore``."""

    def __init__(self, store: UsageStore, flush_interval_s: float = 1.0, batch_size: int = 200) -> None:
        self.store = store
        self._interval = flush_interval_s
        self._batch_size = batch_size
        self._buffer: list[UsageEvent] = []
        self._task: asyncio.Task[None] | None = None
        self._pending: set[asyncio.Task[None]] = set()
        self._lock = asyncio.Lock()

    def record(self, event: UsageEvent) -> None:
        self._buffer.append(event)
        if len(self._buffer) >= self._batch_size:
            task = asyncio.get_running_loop().create_task(self.flush())
            self._pending.add(task)  # keep a reference so the task is not GC'd mid-flight
            task.add_done_callback(self._pending.discard)

    async def flush(self) -> None:
        async with self._lock:
            if not self._buffer:
                return
            batch, self._buffer = self._buffer, []
            try:
                await self.store.write_batch(batch)
            except Exception:
                # Put events back so the next flush retries; cap to avoid unbounded growth.
                self._buffer = (batch + self._buffer)[-50_000:]
                log.warning("usage_flush_failed", events=len(batch))

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            await self.flush()

    async def start(self) -> None:
        await self.store.start()
        self._task = asyncio.create_task(self._loop())

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        await self.flush()
        await self.store.close()
