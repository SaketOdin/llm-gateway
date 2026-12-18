# ADR 0002: Redis (with Lua) for shared state; circuit breakers stay per replica

**Status:** Accepted

## Context
Rate limits, budgets and the response cache must be consistent across N gateway replicas
so the tier can scale horizontally and any replica can serve any request. Budget checks
in particular must not overshoot under concurrent requests.

## Options
1. Sticky routing (tenant -> replica) with in-process state.
2. Postgres rows with `SELECT ... FOR UPDATE`.
3. **Redis**, with each read-check-write as one **Lua script**.

## Decision
Option 3 for rate limits, budgets and cache. The token bucket and the budget
reserve each run as a single atomic `EVAL`, so concurrent replicas cannot race. The
bucket reads `TIME` on the Redis server so clock skew between pods can't over-grant.
Budgets are integer micro-dollar counters (`INCRBY`), keyed per UTC day / month with TTLs.

Circuit breakers are deliberately **not** shared: each replica tracks provider health from
its own traffic.

## Consequences
* (+) Replicas are stateless; HPA can scale freely; sub-millisecond state operations.
* (+) Exact concurrency guarantees, proven by integration tests in CI (200 concurrent
  bucket calls grant exactly the capacity; 50 concurrent reservations never overspend).
* (+) Per-replica breakers add no network hop and no Redis dependency to the failure path.
* (-) Redis becomes a hard dependency (requests fail closed if it's down): use a managed,
  replicated Redis; fail-open rate limiting is on the roadmap.
* (-) Per-replica breakers mean each replica sends its own probe during an outage - a few
  extra failed requests, accepted.
* (-) Redis is not a durable ledger: the usage/cost ledger lives in Postgres.
