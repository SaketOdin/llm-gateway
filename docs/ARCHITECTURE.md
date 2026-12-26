# Architecture

## 1. Problem

Every team in a company wants to call an LLM. If each one integrates with the provider
directly, the company ends up with a dozen copies of the same retry loop, keys pasted
into config files, no way to fail over when one provider has an incident, nobody who
knows which team spent $40k last month, and no way to stop a runaway batch job.

The **LLM gateway** is the one service internal callers talk to instead of the provider.
It centralises routing, reliability, caching, quotas and cost tracking, and speaks the
Anthropic Messages API so existing SDK clients only change their base URL.

### Requirements

| Functional | Non-functional |
|---|---|
| `POST /v1/messages` (Anthropic-shaped), JSON or SSE streaming | Gateway overhead << provider latency (target: < 5 ms p95 in-process) |
| Model **aliases** (`smart`/`balanced`/`fast`) mapped to provider chains | Availability above any single provider: survive a full provider outage |
| Claude via Anthropic API, Amazon Bedrock, Google Vertex AI | Horizontally scalable, stateless replicas |
| Retries, circuit breaking, failover | Strict tenant isolation (cache, usage, budgets) |
| Exact + semantic response cache, opt-out per request | No raw secrets at rest; no prompt bodies in logs |
| Per-tenant rate limits and token / dollar budgets | Observable: RED metrics per provider/model, TTFT, cost, breaker state |
| Per-request usage + cost ledger, `GET /v1/usage` aggregation | Spend control must never overshoot a budget under concurrency |

Out of scope (see roadmap): tool use / multimodal passthrough, prompt management,
output guardrails, per-user (vs per-team) quotas.

## 2. High-level design

```mermaid
flowchart LR
    subgraph Callers
      S1[Search team service]
      S2[Support bot]
      S3[Batch jobs]
    end
    S1 & S2 & S3 -->|x-api-key| LB[Load balancer]
    LB --> G1[Gateway replica]
    LB --> G2[Gateway replica]
    LB --> G3[Gateway replica]
    G1 & G2 & G3 <-->|rate limit Lua, budget Lua,<br/>exact + semantic cache| R[(Redis)]
    G1 & G2 & G3 -->|batched usage events| PG[(Postgres<br/>usage ledger)]
    G1 & G2 & G3 -->|1st choice| A[Anthropic API]
    G1 & G2 & G3 -->|failover| B[Amazon Bedrock]
    G1 & G2 & G3 -->|failover| V[Google Vertex AI]
    P[Prometheus / Grafana] -.->|scrape /metrics| G1
    G1 -.->|OTLP traces| J[Jaeger / Tempo]
```

### Inside one replica (hexagonal architecture)

```mermaid
flowchart TB
    API[api.py<br/>auth, validation, SSE] --> GW[gateway.py<br/>request pipeline]
    GW --> RT[routing.py<br/>alias -> provider chain]
    GW --> REL[reliability.py<br/>retry policy, circuit breaker]
    GW --> CA[cache.py<br/>ResponseCache]
    GW --> Q[quotas.py<br/>RateLimiter, BudgetManager]
    GW --> U[usage.py<br/>UsageRecorder]
    GW --> PR[providers/base.py<br/>Provider port]
    PR --> CL[claude.py<br/>Anthropic / Bedrock / Vertex]
    PR --> FK[fake.py<br/>deterministic fake]
    CA --> KV[(KV port: memory / Redis)]
    CA --> SI[(Semantic index port: memory / Redis)]
    Q --> BS[(Budget store: memory / Redis Lua)]
    U --> US[(Usage store: memory / Postgres)]
    CT[container.py<br/>composition root] -.wires.-> GW
```

Every arrow into a box with a port has an in-memory adapter (tests, single-process
demo) and a production adapter. `container.py` is the only module that knows which
one is in use; tests build the real pipeline with in-memory adapters and the fake
provider, so 80 tests run in under 2 seconds with no infrastructure.

## 3. Request lifecycle

### 3.1 Normal request (cache miss)

```mermaid
sequenceDiagram
    participant C as Caller
    participant G as Gateway
    participant R as Redis
    participant P as Anthropic API
    participant DB as Postgres
    C->>G: POST /v1/messages {model:"smart", ...}
    G->>G: HMAC(api key) -> tenant; validate body
    G->>G: resolve "smart" -> [anthropic: claude-opus-5-5, bedrock: anthropic.claude-opus-5-5]
    G->>R: EVAL token_bucket (atomic)
    G->>R: GET cache:{tenant}:{sha256(request)}
    R-->>G: miss
    G->>R: LRANGE sem:{tenant}:{scope} (semantic)
    R-->>G: best similarity 0.71 < 0.95 -> miss
    G->>R: EVAL budget_reserve(est_in + max_tokens, worst-case $)
    G->>P: messages.create (max_retries=0, timeout)
    P-->>G: 200 {content, usage}
    G->>G: cost = usage x price table (model that actually served)
    G->>R: INCRBY budget (actual - reserved)
    G->>R: SET cache + LPUSH semantic entry
    G--)DB: usage event (async batch, off the hot path)
    G-->>C: 200 {content, usage, gateway:{provider, cost_usd, cache, attempts}}
```

### 3.2 Cache hit

```mermaid
sequenceDiagram
    participant C as Caller
    participant G as Gateway
    participant R as Redis
    C->>G: POST /v1/messages (same request as before)
    G->>R: EVAL token_bucket
    G->>R: GET cache:{tenant}:{hash}
    R-->>G: hit
    G--)G: usage event (cache="exact", cost $0) - no budget reservation
    G-->>C: 200 (gateway.cache="exact", provider="cache")
```

### 3.3 Failover with an open circuit breaker

```mermaid
sequenceDiagram
    participant G as Gateway
    participant BA as Breaker(anthropic)
    participant A as Anthropic API
    participant B as Bedrock
    Note over G,A: earlier: 5 consecutive 5xx/429/timeouts -> breaker OPEN
    G->>BA: allow_request()?
    BA-->>G: no (OPEN, cooldown not elapsed)
    G->>G: FAILOVERS{from=anthropic}++
    G->>B: messages.create(anthropic.claude-opus-5-5)
    B-->>G: 200
    Note over BA: after cooldown: HALF_OPEN, exactly 1 probe request admitted
    G->>BA: allow_request()? (probe)
    G->>A: messages.create
    A-->>G: 200 -> breaker CLOSED, traffic returns
```

### 3.4 Streaming

```mermaid
sequenceDiagram
    participant C as Caller
    participant G as Gateway
    participant P as Provider
    C->>G: POST /v1/messages {stream:true}
    G->>G: auth, rate limit, cache, budget reserve
    G->>P: messages.stream
    alt fails before first event
        P-->>G: 529 / timeout
        G->>G: retry / fail over (nothing sent to client yet)
    end
    P-->>G: first text delta (TTFT measured here)
    G-->>C: HTTP 200 + message_start, content_block_delta ...
    P-->>G: ... deltas ...
    G-->>C: ... deltas (relayed as they arrive) ...
    P-->>G: final message with usage
    G->>G: cost, budget reconcile, usage event, cache store
    G-->>C: message_delta {usage, gateway:{cost_usd}} + message_stop
    Note over G,C: mid-stream failure => SSE "error" event, NO retry,<br/>partial usage billed, upstream stream closed
```

## 4. Key design decisions and trade-offs

### 4.1 Central service vs library vs sidecar

| Option | Pros | Cons |
|---|---|---|
| **Client library** in every service | No extra hop; no new service to run | Every language needs a port; upgrades need every team to redeploy; keys live in every service; no global view for budgets/caching |
| **Sidecar** next to every service | Language-agnostic, local hop | Shared state (budgets, cache) still needs a central store; N copies to upgrade/observe; keys still distributed |
| **Central gateway** (chosen) | One place for keys, routing, budgets, cache, cost data; change models without client deploys | Extra network hop (~1 ms in-region; the in-process pipeline costs ~0.1 ms, see BENCHMARKS.md); must be highly available |

LLM calls take seconds, so a sub-millisecond-to-low-millisecond hop is noise; the
benefit of one control point dominates. The availability risk is handled by running
stateless replicas across zones (k8s HPA + PDB) - see [ADR 0001](adr/0001-central-gateway-service.md).

### 4.2 Shared state in Redis so replicas are stateless

Rate-limit buckets, budget counters and the response cache live in Redis, so any
replica can serve any request and the HPA can add/remove pods freely. Correctness under
concurrency comes from **Lua scripts**: the token bucket and the budget
check-and-reserve each run as one atomic script (no read-modify-write race between
replicas). The token bucket reads time from Redis (`TIME`) rather than the caller, so
clock skew between pods cannot over-grant tokens.

**What is *not* shared:** circuit breaker state is per replica. Each replica learns
provider health from its own traffic, decisions cost no network hop, and the worst
case of per-replica breakers is a handful of extra probe requests during an outage.
A shared breaker would add a Redis dependency to the failure path itself - exactly
when you least want one. See [ADR 0002](adr/0002-redis-shared-state.md).

**If Redis is down:** requests fail at the rate limiter (fail closed). For a cost-control
gateway this is the safer default; a fail-open mode for rate limiting (but not budgets)
is on the roadmap.

### 4.3 Retries, backoff and failover

* Retry only **retryable** errors: 408/409/429/5xx/529, timeouts, connection resets.
  4xx client errors are never retried or failed over: every provider would reject them
  the same way, so retrying multiplies cost and latency. 401/403/404 from a provider
  are treated as *provider misconfiguration*: no retry on that provider, but fail over.
* **Exponential backoff with full jitter** (`uniform(0, min(cap, base * 2^n))`) spreads
  retries from many replicas so they don't synchronise into retry storms.
* **`Retry-After` is honoured** when short; if it exceeds `GW_MAX_RETRY_AFTER_S` the
  gateway fails over immediately instead of holding the connection.
* **SDK retries are disabled** (`max_retries=0`). Retrying in both the SDK and the gateway
  multiplies attempts (2 x 3 = 6) and hides failures from the circuit breaker.
* Worst-case latency is bounded: providers x attempts x `GW_PROVIDER_TIMEOUT_S`.

**Hedged requests** (send to a second provider if the first is slow, take the winner)
cut tail latency but *double the bill* for every hedged request - LLM calls are not
cheap idempotent reads. They are intentionally not implemented; for latency-critical
aliases the right lever is a faster model or streaming. Documented as a roadmap option
with a cost cap.

### 4.4 Why we never retry a stream once bytes are sent

The gateway pulls the **first event** from the provider before it sends the HTTP status,
so connect errors, 429s and 529s that happen before generation starts still get retries,
failover and a proper status code. After the first byte reaches the client:

* a retry would produce a *different* completion (LLM output is not deterministic), so
  the client would receive a spliced, incoherent answer;
* tokens already generated are billed by the provider - a retry pays twice;
* the client may already have acted on the partial output (rendered it to a user).

So mid-stream failures end the stream with an SSE `error` event, the partial usage is
billed (estimated from received text), the breaker records the failure, and the upstream
stream is closed. Client disconnects also close the upstream stream so we stop paying for
tokens nobody will read.

### 4.5 Caching, and the risks of semantic caching

* **Exact cache:** key = `cache:{tenant}:{sha256(canonical request)}`. The canonical form
  normalises string vs block content and sorts keys, and excludes fields that don't change
  output (`stream`, `metadata`).
* **What is cacheable:** LLM output is stochastic, so an exact hit returns *one valid
  sample* for byte-identical input. That is right for FAQ/classification/extraction-style
  traffic and wrong for "give me another idea". Callers opt out per request with
  `Cache-Control: no-cache` (skip lookup, refresh entry) or `no-store` (skip both). Only
  completions that ended normally (`end_turn`/`stop_sequence`/`max_tokens`) are stored;
  refusals and errors never are.
* **Semantic cache:** embeds the user prompt and returns a cached completion if cosine
  similarity >= `GW_SEMANTIC_THRESHOLD` (default **0.95**, deliberately high).
  * **False positives are the real risk**: "How do I *enable* MFA?" vs "How do I *disable*
    MFA?" can be lexically very close. A wrong cached answer is worse than a slow right one.
  * Mitigations implemented: high threshold; the two prompts must have the same words in the
    same order, ignoring case, punctuation and a few filler words; **single-turn prompts only** (multi-turn context
    changes meaning); prompt length cap; the scope key includes tenant, alias, system prompt,
    `max_tokens`, effort and stop sequences, so only the user text is compared fuzzily;
    per-request opt-out.
  * The default embedder is a deterministic **feature-hashing** embedder (offline, no
    model): it catches near-duplicates (case, punctuation), not paraphrases.
    A real embedding model plugs in behind the `Embedder` port, and the threshold must be
    re-tuned on labelled pairs for it.
  * Recommended rollout: shadow mode first (log would-be hits, sample them for review), then
    enable per alias.
* **Tenant isolation:** every key and semantic scope is prefixed with the tenant id.
* **Scale:** the Redis semantic index is a capped list per scope with a brute-force scan
  (fine for hundreds of entries). Past that, use an ANN index (Redis Query Engine HNSW or
  pgvector) behind the same `SemanticIndex` port.

### 4.6 Budgets: pre-check vs post-reconcile consistency

Token usage is only known *after* the call, but the decision to spend must be made
*before*. Options:

| Approach | Overspend under concurrency | False rejections |
|---|---|---|
| Check current spend only, add actual after | **Unbounded**: 100 concurrent requests all see "under budget" | None |
| **Reserve worst case, reconcile after** (chosen) | **Zero** | Near the limit, a request whose worst case doesn't fit is rejected even if its actual cost would have |
| Reserve an estimate (e.g. p90 output) | Bounded but non-zero | Fewer |

We reserve `estimated_input + max_tokens` tokens and that worst case priced at the most
expensive model in the alias chain (failover can land there), atomically in Redis. After
the call we add `actual - reserved` (usually negative); failed calls release the whole
reservation. Callers who set a huge `max_tokens` "just in case" hold more budget while in
flight - the error message tells them to lower it. Counters are integer micro-dollars,
avoiding float drift. See [ADR 0003](adr/0003-budget-reservation-and-402.md).

**Status codes:** rate limit -> **429** + `Retry-After` (seconds; retry soon is correct).
Budget exhausted -> **402** + `Retry-After` until the window resets. Not 429, because SDKs
auto-retry 429s and would hammer the gateway for hours; not 403, because the credentials
are fine. 402 is non-retryable by default and means "a billing/quota decision".

### 4.7 Usage ledger off the hot path

Usage events are buffered and written to Postgres in batches (every 1 s or 200 events).
A crash can lose at most one flush interval of *analytics*; budget enforcement does not
read the ledger (it uses Redis counters), so spend control is unaffected. For
billing-grade guarantees, swap the buffer for an outbox (Redis Stream / Kafka consumer
writing to Postgres) with at-least-once delivery and `request_id` dedup.

## 5. Back-of-envelope capacity estimate

Assumptions: 50 internal teams; average 60 req/s, peak 200 req/s; average request
2,000 input + 500 output tokens; mean provider latency 8 s (streams ~20 s); traffic mix
20% `smart` (Opus), 50% `balanced` (Sonnet), 30% `fast` (Haiku).

| Quantity | Estimate |
|---|---|
| Concurrent in-flight requests at peak (Little's law: 200 req/s x ~10 s) | **~2,000 open connections** |
| Gateway CPU at peak (measured ~0.8 ms CPU/request per worker incl. HTTP) | 200 x 0.8 ms = **0.16 cores** - CPU is not the constraint |
| Replica sizing | Bound by open connections and memory, not CPU: async I/O lets each worker hold hundreds of idle-waiting streams, so ~2,000 in flight fits in a handful of pods. Run a minimum of 3 replicas (one per zone) and let the HPA scale on CPU above that; validate the per-pod connection ceiling with a long-latency load test before relying on it |
| Memory for in-flight state (~50 KB/request) | 2,000 x 50 KB = **~100 MB** across the fleet |
| Redis ops per request (bucket, cache GET, semantic scan, budget reserve + reconcile, cache SET) | ~6 -> **~1,200 ops/s** at peak: <2% of one Redis node |
| Usage rows/day (60 req/s avg) | **~5.2 M rows/day**, ~150 B/row + index -> ~1 GB/day. Partition monthly, roll up daily, keep raw 90 days |
| Average cost per request (mix above) | 0.2 x $0.018 + 0.5 x $0.009 + 0.3 x $0.00045 = **~$0.0082** |
| Spend | 5.2 M req/day x $0.0082 = **~$43k/day (~$1.3 M/month)** |
| Value of caching | Every 10% of traffic served from cache saves ~**$130k/month** at this volume |

The last two rows are why the gateway exists: at this scale, budgets, cost attribution and
cache hit rate are worth more than the gateway's entire infrastructure bill.

## 6. Failure modes

| Failure | Detection | Behaviour | Residual risk |
|---|---|---|---|
| Provider returns 429/5xx/529 | Error classification in adapter | Backoff + retry, then failover; breaker opens after 5 consecutive failures | Added latency during the first failures |
| Provider fully down | Breaker OPEN | Skip it instantly, serve from next provider; half-open probe after cooldown | Capacity of the fallback provider/quota |
| Provider slow (hangs) | Per-attempt timeout / stream idle timeout | Counted as failure -> retry/failover | Worst-case latency = chain x attempts x timeout |
| Stream breaks mid-response | Exception while relaying | SSE `error` event, partial billing, no retry (4.4) | Client gets partial output |
| Client disconnects mid-stream | Generator closed | Upstream stream closed, partial usage billed | - |
| Bad request (400) | Provider 4xx | Returned to caller immediately, no retry, breaker untouched | - |
| Redis unavailable | Exceptions from limiter/cache | Requests fail closed (500); `/readyz` reports not ready | Gateway outage; mitigated by managed Redis with replica + failover |
| Postgres unavailable | Usage flush fails | Events kept in memory buffer (capped) and retried | Analytics loss on crash beyond buffer cap |
| Replica crash | k8s liveness/readiness | LB stops routing; in-flight requests fail, callers retry | In-flight streams lost |
| Runaway caller | Rate limiter / budget | 429 / 402 | - |
| Semantic false positive | Offline review of sampled hits | High threshold, single-turn only, opt-out header | Wrong answer served (mitigated, not eliminated) |
| Price table out of date | Reconciliation vs provider invoices | Unknown models billed at the highest known rate, never $0 | Mis-attributed cost until updated |

## 7. Security

* **API keys:** 256-bit random (`gw_...`), stored only as **HMAC-SHA256 with a server-side
  pepper** (`app/auth.py`). Fast hashing is correct here: keys are not low-entropy passwords
  and lookup must be O(1) per request. A leaked key table is useless without the pepper.
  Prod refuses to start with the dev pepper.
* **Provider credentials** never appear in config files: the Anthropic SDK clients read
  `ANTHROPIC_API_KEY` (or an `ant auth login` profile), the AWS credential chain (IRSA in
  k8s) and GCP ADC, all injected from a secret store.
* **Logs:** prompt/response bodies are never logged (`GW_LOG_PROMPTS=false`), and every log
  line passes through a PII/secret redaction processor (emails, card numbers, phone numbers,
  SSNs, `sk-ant-` / `gw_` / AWS keys) as defence in depth.
* **Input limits:** request body cap (`GW_MAX_REQUEST_BYTES`, 413), `max_tokens` cap,
  strict schema (`extra="forbid"`): unknown fields are rejected, not forwarded.
* **Tenant isolation:** cache keys, semantic scopes, budgets and usage queries are all keyed
  by tenant; only `admin` keys can read other tenants' usage or inject faults; fault
  injection is hard-disabled when `GW_ENV=prod`.
* **Container:** non-root UID, read-only root FS, all capabilities dropped (k8s manifest).

## 8. Observability

Metrics (`app/observability.py`) and the PromQL behind the Grafana dashboard
(`deploy/grafana/dashboards/llm-gateway.json`):

| Question | PromQL |
|---|---|
| Traffic by alias / outcome | `sum by (alias, status) (rate(gateway_requests_total[1m]))` |
| End-to-end p95 | `histogram_quantile(0.95, sum by (le) (rate(gateway_request_seconds_bucket[5m])))` |
| Provider p95 by model | `histogram_quantile(0.95, sum by (le, provider, model) (rate(gateway_provider_seconds_bucket[5m])))` |
| Streaming TTFT p95 | `histogram_quantile(0.95, sum by (le, provider) (rate(gateway_ttft_seconds_bucket[5m])))` |
| Gateway overhead p95 | `histogram_quantile(0.95, sum by (le) (rate(gateway_overhead_seconds_bucket[5m])))` |
| Cache hit ratio | `sum(rate(gateway_cache_lookups_total{result=~"exact\|semantic"}[5m])) / sum(rate(gateway_cache_lookups_total[5m]))` |
| Breaker state | `max by (provider) (gateway_circuit_state)` (0 closed, 1 half-open, 2 open) |
| Retries / failovers | `rate(gateway_retries_total[1m])`, `rate(gateway_failovers_total[1m])` |
| Spend per tenant per hour | `sum by (tenant) (increase(gateway_cost_usd_total[1h]))` |

Suggested alerts: breaker open > 2 min; failover rate > 5% for 10 min; p95 overhead > 25 ms;
a tenant's spend rate projecting past its monthly budget.

Logs are structured (JSON in prod) with a request id on every line (echoed as
`X-Request-ID`). With the `otel` extra, FastAPI spans plus child spans per cache lookup
and per provider attempt are exported over OTLP (Jaeger in docker-compose).

## 9. Content blocks, tools and model settings

The request schema is the Messages API. Content blocks (text, image, document, tool_use,
tool_result, thinking, redacted_thinking) are validated by `type` only and passed through
unchanged, as are `tools`, `tool_choice`, `thinking`, `output_config` and the sampling
fields. The gateway adds nothing the caller did not send; a model that rejects a setting
answers 400 and the caller sees it. Responses and streams carry every block the model
produced (tool_use input arrives as `input_json_delta` events).

Caching with blocks:
* The exact-cache key covers the blocks and settings; a text-only request keeps the key it
  had before blocks were supported, so existing entries stay valid.
* The semantic cache only takes text-only single-turn requests - a fuzzy match on a
  request with tools or attachments is not safe.
* `tool_use` answers are never cached (the stop reason is not cacheable), so a replay can
  never hand back another call's tool ids.
* Budget pre-checks estimate images at ~1,600 tokens each plus the serialised tool
  definitions; the real usage from the provider reconciles the counters afterwards.

## 10. Roadmap

* Cache-aware cost attribution for prompt caching (`cache_control` is passed through on
  system blocks and content blocks; reads and writes are not yet priced separately).
* Weighted / latency-aware routing and per-alias canaries for model upgrades.
* Budget fail-open/fail-closed policy per tenant; soft-limit alerts at 80%.
* Real embedding model + ANN index for the semantic cache; shadow-mode evaluation.
* Outbox-based usage ledger for billing-grade delivery; daily rollup tables.
* Hedged requests behind a cost cap for latency-critical aliases.
* OIDC / workload identity for callers instead of static keys.
