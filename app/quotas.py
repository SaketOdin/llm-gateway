"""Per-tenant request rate limits and token/dollar budgets.

Two different controls, deliberately separate:

* **Rate limit** (requests per minute, token bucket) protects the gateway and the
  shared provider quota from bursts. Rejection -> 429 + Retry-After (seconds).
* **Budget** (tokens per UTC day, USD per UTC month) is a spend control. It uses a
  *reserve -> reconcile* protocol:

    1. Before calling the provider, atomically reserve the worst case
       (estimated input tokens + max_tokens, and its cost). If the reservation
       would exceed the limit, reject with 402 before any money is spent.
    2. After the call, reconcile: add (actual - reserved), usually negative.
       A failed call reconciles to zero.

  This bounds overspend to zero for concurrent requests (each one holds its worst
  case) at the cost of being conservative near the limit - the trade-off is
  discussed in docs/ARCHITECTURE.md.

Each control has an in-memory adapter (single process, tests) and a Redis adapter
whose read-check-write runs inside one Lua script, so N gateway replicas cannot race.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

from redis.asyncio import Redis

# ------------------------------------------------------------------ rate limiting


class RateLimiter(Protocol):
    async def allow(self, key: str, per_minute: int) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds)."""
        ...


class MemoryTokenBucket:
    def __init__(self) -> None:
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = asyncio.Lock()

    async def allow(self, key: str, per_minute: int) -> tuple[bool, float]:
        capacity, rate = float(per_minute), per_minute / 60.0
        async with self._lock:
            now = time.monotonic()
            tokens, last = self._buckets.get(key, (capacity, now))
            tokens = min(capacity, tokens + (now - last) * rate)
            if tokens >= 1:
                self._buckets[key] = (tokens - 1, now)
                return True, 0.0
            self._buckets[key] = (tokens, now)
            return False, (1 - tokens) / rate


# The whole read-modify-write runs atomically inside Redis. `TIME` is read on the
# Redis server, so replicas with skewed clocks still agree on refill timing.
_TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local state = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(state[1]) or capacity
local ts = tonumber(state[2]) or now
tokens = math.min(capacity, tokens + math.max(0, now - ts) * rate)
local allowed = 0
if tokens >= 1 then tokens = tokens - 1; allowed = 1 end
redis.call('HSET', key, 'tokens', tokens, 'ts', now)
redis.call('EXPIRE', key, math.ceil(capacity / rate) * 2)
return {allowed, tostring((1 - tokens) / rate)}
"""


class RedisTokenBucket:
    def __init__(self, redis: Redis) -> None:
        self._script = redis.register_script(_TOKEN_BUCKET_LUA)

    async def allow(self, key: str, per_minute: int) -> tuple[bool, float]:
        allowed, retry = await self._script(keys=[f"rl:{key}"], args=[per_minute, per_minute / 60.0])
        return bool(int(allowed)), max(0.0, float(retry))


# ------------------------------------------------------------------------ budgets

MICROS = 1_000_000  # dollars are stored as integer micro-dollars: no float drift in Redis


@dataclass(frozen=True)
class BudgetLimits:
    daily_tokens: int  # 0 = unlimited
    monthly_usd: float  # 0 = unlimited


@dataclass(frozen=True)
class Reservation:
    tenant: str
    day_key: str
    month_key: str
    tokens: int
    micros: int


@dataclass(frozen=True)
class BudgetDecision:
    allowed: bool
    reservation: Reservation | None
    reason: str | None = None  # "daily_tokens" | "monthly_usd"
    retry_after_s: int = 0
    used_tokens: int = 0
    used_usd: float = 0.0


def _windows(now: datetime) -> tuple[str, str, int, int]:
    """Return (day_id, month_id, seconds_to_day_end, seconds_to_month_end) in UTC."""
    day_end = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    first_next_month = (now.replace(day=1) + timedelta(days=32)).replace(
        day=1, hour=0, minute=0, second=0, microsecond=0
    )
    return (
        now.strftime("%Y%m%d"),
        now.strftime("%Y%m"),
        max(1, int((day_end - now).total_seconds())),
        max(1, int((first_next_month - now).total_seconds())),
    )


class BudgetStore(Protocol):
    async def reserve(
        self, day_key: str, month_key: str, tokens: int, micros: int, limits: BudgetLimits,
        day_ttl: int, month_ttl: int,
    ) -> tuple[int, int, int]:
        """Atomically check+add. Return (status, used_tokens, used_micros);
        status 1 = reserved, 0 = token limit, -1 = dollar limit."""
        ...

    async def adjust(self, day_key: str, month_key: str, tokens: int, micros: int) -> None: ...

    async def usage(self, day_key: str, month_key: str) -> tuple[int, int]: ...


class MemoryBudgetStore:
    def __init__(self) -> None:
        self._counters: dict[str, int] = {}
        self._lock = asyncio.Lock()

    async def reserve(
        self, day_key: str, month_key: str, tokens: int, micros: int, limits: BudgetLimits,
        day_ttl: int, month_ttl: int,
    ) -> tuple[int, int, int]:
        async with self._lock:
            t, u = self._counters.get(day_key, 0), self._counters.get(month_key, 0)
            if limits.daily_tokens and t + tokens > limits.daily_tokens:
                return 0, t, u
            if limits.monthly_usd and u + micros > int(limits.monthly_usd * MICROS):
                return -1, t, u
            self._counters[day_key], self._counters[month_key] = t + tokens, u + micros
            return 1, t + tokens, u + micros

    async def adjust(self, day_key: str, month_key: str, tokens: int, micros: int) -> None:
        async with self._lock:
            self._counters[day_key] = max(0, self._counters.get(day_key, 0) + tokens)
            self._counters[month_key] = max(0, self._counters.get(month_key, 0) + micros)

    async def usage(self, day_key: str, month_key: str) -> tuple[int, int]:
        return self._counters.get(day_key, 0), self._counters.get(month_key, 0)


_BUDGET_RESERVE_LUA = """
local t = tonumber(redis.call('GET', KEYS[1]) or '0')
local u = tonumber(redis.call('GET', KEYS[2]) or '0')
local tok, mic = tonumber(ARGV[1]), tonumber(ARGV[2])
local tok_limit, mic_limit = tonumber(ARGV[3]), tonumber(ARGV[4])
if tok_limit > 0 and t + tok > tok_limit then return {0, t, u} end
if mic_limit > 0 and u + mic > mic_limit then return {-1, t, u} end
t = redis.call('INCRBY', KEYS[1], tok)
u = redis.call('INCRBY', KEYS[2], mic)
redis.call('EXPIRE', KEYS[1], ARGV[5])
redis.call('EXPIRE', KEYS[2], ARGV[6])
return {1, t, u}
"""


class RedisBudgetStore:
    def __init__(self, redis: Redis) -> None:
        self._r = redis
        self._reserve = redis.register_script(_BUDGET_RESERVE_LUA)

    async def reserve(
        self, day_key: str, month_key: str, tokens: int, micros: int, limits: BudgetLimits,
        day_ttl: int, month_ttl: int,
    ) -> tuple[int, int, int]:
        status, t, u = await self._reserve(
            keys=[day_key, month_key],
            args=[tokens, micros, limits.daily_tokens, int(limits.monthly_usd * MICROS),
                  day_ttl + 3600, month_ttl + 86400],
        )
        return int(status), int(t), int(u)

    async def adjust(self, day_key: str, month_key: str, tokens: int, micros: int) -> None:
        pipe = self._r.pipeline()
        pipe.incrby(day_key, tokens)
        pipe.incrby(month_key, micros)
        await pipe.execute()

    async def usage(self, day_key: str, month_key: str) -> tuple[int, int]:
        t, u = await self._r.mget(day_key, month_key)
        return int(t or 0), int(u or 0)


class BudgetManager:
    def __init__(self, store: BudgetStore, clock: type[datetime] = datetime) -> None:
        self._store = store
        self._clock = clock

    def _keys(self, tenant: str) -> tuple[str, str, int, int]:
        day, month, day_ttl, month_ttl = _windows(self._clock.now(UTC))
        return f"budget:{tenant}:tok:{day}", f"budget:{tenant}:usd:{month}", day_ttl, month_ttl

    async def reserve(
        self, tenant: str, tokens: int, cost_usd: float, limits: BudgetLimits
    ) -> BudgetDecision:
        day_key, month_key, day_ttl, month_ttl = self._keys(tenant)
        micros = int(round(cost_usd * MICROS))
        status, used_t, used_u = await self._store.reserve(
            day_key, month_key, tokens, micros, limits, day_ttl, month_ttl
        )
        if status == 1:
            return BudgetDecision(
                True, Reservation(tenant, day_key, month_key, tokens, micros),
                used_tokens=used_t, used_usd=used_u / MICROS,
            )
        reason, retry = ("daily_tokens", day_ttl) if status == 0 else ("monthly_usd", month_ttl)
        return BudgetDecision(False, None, reason, retry, used_t, used_u / MICROS)

    async def reconcile(self, reservation: Reservation, actual_tokens: int, actual_cost_usd: float) -> None:
        """Replace the reserved worst case with what the provider actually billed."""
        await self._store.adjust(
            reservation.day_key,
            reservation.month_key,
            actual_tokens - reservation.tokens,
            int(round(actual_cost_usd * MICROS)) - reservation.micros,
        )

    async def current(self, tenant: str) -> tuple[int, float]:
        day_key, month_key, _, _ = self._keys(tenant)
        tokens, micros = await self._store.usage(day_key, month_key)
        return tokens, micros / MICROS
