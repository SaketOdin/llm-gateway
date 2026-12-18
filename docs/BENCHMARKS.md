# Benchmarks

All numbers below were **measured** with `loadtest/run.py` on 2026-12-18. Raw results
are committed in [`loadtest/results/`](../loadtest/results/).

## Methodology

* **System under test:** the real gateway, started by the load test as a separate
  `uvicorn` process (**1 worker**), in-memory state backends, routing to the
  deterministic **fake provider** (`app/providers/fake.py`). The fake provider sleeps for
  a configurable latency (50 ms +/- 10 ms unless stated) and generates a deterministic
  answer, so we measure the gateway, not a vendor.
* **Load generator:** `httpx` + `asyncio`, N concurrent virtual users, each with its own
  keep-alive connection, running a fixed number of requests (closed-loop). It runs **on
  the same machine** as the gateway and competes for CPU.
* **Three latency views:**
  * *end-to-end* - what the client measured;
  * *client-observed overhead* - end-to-end minus the provider time the gateway reports in
    `x-gateway-provider-latency-ms` (includes HTTP, uvicorn, event-loop scheduling, the
    load generator itself);
  * *pipeline overhead* - measured inside the gateway: `gateway.latency_ms -
    provider_latency_ms` from the response body. This is the cost of routing, rate
    limiting, cache lookup, budget reserve/reconcile, cost calculation, metrics and the
    usage event.
* Cache-miss scenarios send `Cache-Control: no-store` with unique prompts, so every
  request reaches the provider.
* 500 warm-up requests precede each run.

**Machine caveat:** Windows 11 laptop, Qualcomm ARMv8 64-bit CPU (12 cores), Python
3.13.15. Windows has no `uvloop` and a coarse default timer (~15.6 ms), which inflates the
fake provider's sleeps (a 50 ms sleep measures ~57 ms) and the client-observed overhead.
The gateway and load generator share the machine. Run-to-run variance was roughly
+/-25% on throughput. Treat absolute numbers as a lower bound for a Linux server; the
*relative* results (cache vs miss, failover vs healthy, pipeline overhead) are the point.

Reproduce:

```bash
python -m loadtest.run --requests 3000 --concurrency 32                       # all scenarios
python -m loadtest.run --smoke --requests 2000 --concurrency 64 --provider-latency-ms 0
python -m loadtest.run --smoke --requests 2000 --concurrency 8
```

## Results

### 1. Gateway pipeline overhead (inside the process)

| Load | Pipeline overhead p50 | p95 |
|---|---|---|
| 8 concurrent, 50 ms provider (119 req/s) | **0.12 ms** | **0.30 ms** |
| 32 concurrent, 50 ms provider (347 req/s) | 0.11 ms | 0.21 ms |
| 64 concurrent, 0 ms provider (1,202 req/s, CPU-saturated) | 0.06 ms | 0.10 ms |

Everything the gateway *adds* (auth excluded) costs about a tenth of a millisecond:
four orders of magnitude below a typical LLM call (1-30 s).

### 2. Throughput of one worker

| Scenario | Concurrency | Throughput | p50 | p95 | p99 |
|---|---|---|---|---|---|
| Provider latency 0 ms (pure gateway + HTTP cost) | 64 | **1,202 req/s** | 52.5 ms | 58.0 ms | 74.3 ms |
| Provider latency 50 ms, low load | 8 | 119 req/s | 66.3 ms | 88.4 ms | 100.4 ms |
| Provider latency 50 ms | 32 | 347 req/s | 92.4 ms | 115.3 ms | 128.4 ms |

With a 0 ms provider the single worker saturates at ~1,200 req/s, i.e. **~0.8 ms of CPU
per request**, almost all of it HTTP parsing / JSON / uvicorn rather than gateway logic
(see section 1). Latency at that point is pure queueing. With a real provider the
throughput follows Little's law (`concurrency / latency`) and the gateway is idle most of
the time - real deployments are bound by open connections, not CPU.

Client-observed overhead at low load (8 concurrent) was 7.7 ms p50 / 24.6 ms p95; at 32
concurrent on this laptop, 31 ms p50 / 45 ms p95 - dominated by Windows timer granularity,
the single uvicorn worker's event loop, and the co-located load generator.

### 3. Cache effect (32 concurrent, 50 ms provider)

| Scenario | Throughput | p50 | p95 | p99 | Cost per request |
|---|---|---|---|---|---|
| Cache miss (unique prompts) | 347 req/s | 92.4 ms | 115.3 ms | 128.4 ms | provider price |
| Exact-cache hit (20 hot prompts) | **1,183 req/s** | **26.5 ms** | **30.3 ms** | 47.4 ms | **$0** |

A hit is **3.5x faster at p50 and serves 3.4x the throughput**; against a real 2-10 s LLM
call the latency saving is ~100x. 100% of the 3,000 hit-scenario requests were served
from cache.

### 4. Streaming (32 concurrent, 50 ms provider, ~20 deltas per response)

| Throughput | Total p50 | Total p95 | TTFT p50 | TTFT p95 |
|---|---|---|---|---|
| 282 req/s | 112.3 ms | 143.5 ms | 108.0 ms | 137.3 ms |

TTFT is measured by the client at the first `content_block_delta`; the gateway pulls the
first provider event before sending headers (so it can still fail over), which is why
TTFT ~ provider latency + overhead.

### 5. Provider outage: circuit breaker + failover (32 concurrent, 50 ms provider)

The load test runs three timed phases and injects a 100% failure rate (503) into the
primary fake provider via `POST /v1/admin/fake-providers/fake-primary` (breaker
threshold 5 consecutive failures, cooldown 2 s for the test).

| Phase | Duration | Requests | Errors | Throughput | p50 | p95 | p99 | Served by |
|---|---|---|---|---|---|---|---|---|
| 1. Healthy | 3 s | 1,032 | **0** | 336 req/s | 95.7 ms | 120.4 ms | 129.3 ms | primary 100% |
| 2. Primary 100% failing | 5 s | 1,792 | **0** | 352 req/s | 89.8 ms | 113.9 ms | 163.3 ms | secondary 100% |
| 3. Primary healed | 3 s | 1,030 | **0** | 336 req/s | 95.5 ms | 115.5 ms | 131.2 ms | primary 97%, secondary 3% |

Counters after the run (`/metrics`):

```
gateway_circuit_transitions_total{provider="fake-primary",to="open"} 3
gateway_circuit_transitions_total{provider="fake-primary",to="half_open"} 3
gateway_circuit_transitions_total{provider="fake-primary",to="closed"} 1
gateway_retries_total{provider="fake-primary",reason="503"} 34
gateway_failovers_total{alias="fast",from_provider="fake-primary"} 1823
```

What happened:

* **Zero client-visible errors** through a total outage of the primary provider.
* The breaker opened after the first 5 consecutive failures; only **34 retries** were ever
  spent on the dead provider - after that, requests skipped it with no wasted attempt.
* During the outage the breaker went OPEN -> HALF_OPEN -> OPEN twice (each 2 s cooldown
  admitted one probe, which failed), then closed on the first successful probe after the
  provider healed. Traffic returned to the primary within the cooldown (31 requests in
  phase 3 still went to the secondary).
* Tail latency during the outage rose only at p99 (+34 ms) - the cost of the requests that
  hit the failing provider before the breaker opened.

## CI gate

The `loadtest-smoke` job runs 1,000 cache-miss requests at concurrency 32 against the
fake provider on a GitHub-hosted runner and fails the build if throughput drops below
100 req/s or any request errors. The JSON result is uploaded as a build artifact.
