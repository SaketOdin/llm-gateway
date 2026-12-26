# Interview guide: questions you should be able to answer about this project

Read `ARCHITECTURE.md` and `BENCHMARKS.md` first, then practise these out loud. Each
answer points at the file where the idea lives so you can show the code.

## The 60-second pitch

"In most companies every team ends up calling LLM providers directly, each with its own
retry loop and keys, and nobody can answer who spent what. I built a gateway that speaks the Anthropic
Messages API, so teams just change their base URL. It maps capability aliases like
`smart` and `fast` to an ordered chain of providers - Anthropic API, then Bedrock, then
Vertex - with jittered retries, per-provider circuit breakers and failover. It caches
responses (exact and semantic) per tenant, enforces per-team rate limits and token/dollar
budgets atomically in Redis, and records the cost of every request. In load tests the
gateway logic adds about 0.1 ms per request, and during a total outage of the primary
provider it served every request with zero errors."

## Architecture

**Q: Walk me through a request.** (`app/gateway.py`, `Gateway.complete`)
Authenticate (HMAC of the key -> tenant), validate, resolve alias to a provider chain,
rate-limit, exact then semantic cache lookup, reserve budget, walk the provider chain with
retries/breaker/failover, compute cost from the provider's usage, reconcile budget, emit a
usage event (async), store in cache, return. Sequence diagram in ARCHITECTURE section 3.1.

**Q: Why a central service and not a library?** (ADR 0001)
One place for keys, budgets, cache and cost data; model changes without client deploys.
The cost is one network hop (~1 ms) versus LLM calls of seconds; I measured the
in-process overhead at ~0.1 ms p50.

**Q: How is the code structured?** (`app/container.py`)
Hexagonal: the pipeline depends on ports (Provider, RateLimiter, BudgetStore, caches,
UsageStore). Each port has an in-memory adapter and a production one (Redis, Postgres,
Claude SDK). `container.py` is the only composition root. That's why 80 tests exercise the
full pipeline in under 2 seconds with no infrastructure.

**Q: How do replicas stay consistent?** (`app/quotas.py`, ADR 0002)
All shared state is in Redis. Rate limit and budget checks are single Lua scripts - atomic,
so two replicas can't both take the last token. The bucket uses Redis `TIME` so pod clock
skew doesn't matter. Integration tests in CI fire 200 concurrent calls at a bucket of 50
and assert exactly 50 succeed.

## Reliability

**Q: Which errors do you retry?** (`app/providers/base.py`, `app/providers/claude.py`)
429, 408, 409, 5xx, 529, timeouts, connection errors. Never 400/422 - every provider would
reject it the same way. 401/403/404 mean that *provider* is misconfigured: no retry there,
but fail over. Classification happens in the adapter so the core is provider-agnostic.

**Q: Why jitter?** (`app/reliability.py`, `RetryPolicy.backoff`)
Without jitter, all replicas retry at the same instants and hammer a recovering provider
(thundering herd). Full jitter - `uniform(0, min(cap, base*2^n))` - spreads them out.

**Q: What about `Retry-After`?**
Honoured when short; if it's longer than `GW_MAX_RETRY_AFTER_S` we fail over immediately
instead of holding a connection.

**Q: Why did you disable the SDK's own retries?** (`build_claude_provider`)
Retry amplification: SDK retries x gateway retries multiplies attempts and hides failures
from the circuit breaker. One layer owns retries.

**Q: Explain your circuit breaker.** (`CircuitBreaker`)
Closed -> open after N consecutive failures; open rejects instantly; after a cooldown it
goes half-open and admits a limited number of probes; a probe success closes it, a failure
reopens it and restarts the cooldown. A 400 during half-open releases the probe slot
without counting as health signal. Breaker state is exported as a gauge.

**Q: Why is breaker state per replica, not in Redis?**
Each replica sees provider health from its own traffic; local decisions need no network
hop; and a shared breaker would put Redis on the failure path. Cost: a few extra probes.

**Q: Show me it works.** (BENCHMARKS section 5)
100% failure injected into the primary: zero client errors, breaker opened after 5
failures, only 34 retries ever spent on the dead provider, traffic returned within the
2 s cooldown after it healed.

**Q: Why don't you retry a stream that fails halfway?** (ARCHITECTURE 4.4)
The second provider would generate a different completion, so the client would get a
spliced answer; we'd pay twice; and the client may already have shown the text. So we
retry/fail over only *before the first byte* - the gateway pulls the first provider event
before sending headers - and mid-stream failures end with an SSE `error` event.

**Q: Hedged requests?**
They cut tail latency but double the bill for hedged calls; LLM calls aren't cheap reads.
Deliberately not implemented; would add behind a cost cap for latency-critical aliases.

## Caching

**Q: How does the exact cache key work?** (`MessagesRequest.fingerprint`)
SHA-256 of a canonical JSON of everything that affects output (alias, system, messages,
max_tokens, stop sequences, effort), with string vs block content normalised, prefixed by
tenant. `stream` and `metadata` are excluded.

**Q: Isn't caching an LLM wrong, since outputs vary?**
An exact hit returns one valid sample for identical input - right for FAQ, classification
and extraction traffic. Callers who want a fresh sample send `Cache-Control: no-cache`
(or `no-store`). Refusals and errors are never cached.

**Q: What's the danger of the semantic cache?** (ARCHITECTURE 4.5)
False positives: "enable MFA" vs "disable MFA" can be lexically close, and a wrong cached
answer is worse than a slow correct one. Mitigations: 0.95 threshold, same words in the same order, single-turn only,
prompt-length cap, scope includes system prompt/max_tokens/effort, tenant isolation,
opt-out header, and a shadow-mode rollout to measure precision before enabling.

**Q: Why a hashing embedder?** (`app/embeddings.py`)
Runs offline and deterministically (good for tests/CI) and catches near-duplicates. It
doesn't understand paraphrase - in production you'd plug a real embedding model into the
`Embedder` port and re-tune the threshold on labelled pairs.

**Q: How much does caching help?** (BENCHMARKS section 3)
On the fake provider: p50 92 ms -> 27 ms and 3.4x throughput, at $0. Against a real LLM
it's ~100x latency. In the capacity estimate, every 10% hit rate is ~$130k/month.

## Quotas, budgets and cost

**Q: Rate limit vs budget - why both?** (`app/quotas.py`)
Rate limit (requests/min, token bucket) protects capacity from bursts -> 429 + Retry-After.
Budget (tokens/day, USD/month) is spend control -> 402. Different questions, different
windows, different client behaviour.

**Q: How do you enforce a budget when cost is only known afterwards?** (ADR 0003)
Reserve the worst case (estimated input + max_tokens, priced at the most expensive model in
the chain) atomically, then reconcile with actual usage. Zero overspend under concurrency;
the trade-off is conservative rejections near the limit.

**Q: Why 402?**
429 gets auto-retried by SDKs (they'd hammer us until midnight); 403 implies bad
credentials. 402 isn't auto-retried and means "billing/quota decision".

**Q: How is cost computed?** (`app/pricing.py`)
Per-model USD per 1M tokens for input, output, cache read and cache write; platform
prefixes (`anthropic.` for Bedrock) are stripped. We bill `response.model` - the model that
actually served, which can differ after a server-side refusal fallback. Unknown models are
billed at the highest known rate, never $0.

**Q: Why not write usage synchronously?** (`app/usage.py`, `UsageRecorder`)
A DB insert per request adds latency. Batched async writes; a crash loses at most one
flush interval of analytics, and budgets don't depend on it. Billing-grade -> outbox.

## Claude specifics

**Q: How do you call Claude on three platforms?** (`app/providers/claude.py`)
The official `anthropic` SDK has `AsyncAnthropic`, `AsyncAnthropicBedrockMantle` and
`AsyncAnthropicVertex` with the same `messages.create/stream` surface, so one adapter class
covers all three; only construction differs. Bedrock model ids take the `anthropic.`
prefix; Vertex uses the bare id. Credentials come from each platform's standard chain.

**Q: What request parameters do you forward?**
Everything the Messages API defines that changes the answer: `model`, `system` (blocks with
`cache_control` are kept), `messages` with any content block, `max_tokens`,
`stop_sequences`, `tools`, `tool_choice`, `thinking`, `output_config` (`effort` is a
shorthand for `output_config.effort`) and the sampling fields. Nothing is added: current
models think adaptively by default, so an omitted `thinking` stays omitted. Whether a
model accepts a setting is the model's call, so a rejection comes back as its 400 instead
of the gateway guessing per model. Unknown top-level fields are still a 400
(`extra="forbid"`), and assistant prefill is rejected.

## Scaling and operations

**Q: Back-of-envelope: how many replicas?** (ARCHITECTURE section 5)
200 req/s peak x ~10 s per call = ~2,000 concurrent connections. CPU is ~0.8 ms per
request including HTTP, so 0.16 cores - the constraint is connections and memory, not CPU.
Min 3 replicas for zone redundancy, HPA on CPU, PDB minAvailable 2.

**Q: What breaks first at 10x?**
Semantic cache brute-force scans (move to an ANN index), usage table size (partition,
roll up), and provider quotas (that's what multi-provider failover and budgets are for).

**Q: What do you alert on?** (ARCHITECTURE section 8)
Breaker open > 2 min, failover rate > 5%, p95 overhead > 25 ms, spend projection past a
tenant's budget.

**Q: How do you secure it?** (ARCHITECTURE section 7)
Keys stored as peppered HMAC-SHA256 (fast hash is right for 256-bit random tokens; O(1)
lookup), provider creds only from env/secret store/IRSA, no bodies in logs plus a PII
redaction processor, body-size limit, strict schema, tenant-scoped everything, non-root
read-only container.

## What I'd do next

Tool use/multimodal passthrough, latency-aware weighted routing with canaries for model
upgrades, a real embedding model with shadow evaluation, outbox-based ledger, OIDC for
callers. (ARCHITECTURE section 9)

## Honest limitations to volunteer

* Benchmarks are on a Windows laptop with the load generator co-located; the in-process
  overhead number is the robust one.
* The Redis and Postgres adapters are covered by integration tests that run in CI
  service containers (not in a production deployment).
* The semantic cache uses a lexical embedder by default; precision on paraphrases is not
  measured.
