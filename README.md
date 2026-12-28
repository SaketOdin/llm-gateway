# LLM Gateway

A production-style **LLM gateway**: the single service internal teams call instead of
calling LLM providers directly. It speaks the **Anthropic Messages API**, routes model
aliases to **Claude** on the Anthropic API, **Amazon Bedrock** and **Google Vertex AI**,
and centralises **reliability** (retries, circuit breakers, failover), **caching** (exact +
semantic), **quotas** (rate limits and token/dollar budgets) and **cost tracking**.

Built to demonstrate AI-platform engineering and backend system design, with measured
performance numbers and the design trade-offs written down.

![CI](https://github.com/SaketOdin/llm-gateway/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Contents

- [The problem](#the-problem)
- [The solution](#the-solution)
- [Highlights](#highlights)
- [Architecture](#architecture)
- [High-level design](#high-level-design)
- [Low-level design](#low-level-design)
- [Design decisions](#design-decisions)
- [Quick start](#quick-start)
- [Benchmarks (measured)](#benchmarks-measured)
- [API](#api)
- [Project layout](#project-layout)
- [Configuration](#configuration)
- [Built with](#built-with)
- [Run in a dev container](#run-in-a-dev-container)
- [Known limits](#known-limits)
- [Glossary](#glossary)
- [License](#license)

## The problem

When every team calls an AI provider directly, the same problems appear in each app:

- **No cost control.** A loop in one service can spend the month's budget overnight, and nobody can say which team did it.
- **Fragile calls.** Each team writes its own retries, or none. If the provider has an outage, everything stops.
- **Keys everywhere.** Provider keys end up in many repositories.
- **Hard-coded models.** Moving to a newer model means changing every app.
- **Paying twice** for the same question.

## The solution

One service between the apps and the model providers. It speaks the Anthropic Messages API, so apps change only the address and the key. Every request goes through the same steps:

1. Check the key and find the team.
2. Turn an alias such as `fast` or `smart` into a real model.
3. Check the rate limit.
4. Look for a saved answer.
5. **Reserve** the highest possible cost from the budget.
6. Call the provider, with retries and a move to the next provider if needed.
7. Replace the reserved amount with the real cost, and record it.

## Highlights

| Area | What's implemented |
|---|---|
| **Unified API** | `POST /v1/messages` (Anthropic-shaped request/response, SSE streaming with token accounting at the end); aliases `smart` -> `claude-opus-5-5`, `balanced` -> `claude-sonnet-5-5`, `fast` -> `claude-haiku-5-5` from a JSON routing table |
| **Providers** | One adapter over the official `anthropic` SDK for the Anthropic API, Bedrock and Vertex; a deterministic fake provider with injectable latency / 5xx / 429 for tests, CI and load tests |
| **Reliability** | Retries only on retryable errors with exponential backoff + full jitter and `Retry-After`; per-provider circuit breaker (closed / open / half-open); ordered failover; per-attempt and stream-idle timeouts; no retries once stream bytes are sent |
| **Caching** | Exact-match cache on a normalised request hash + semantic cache (cosine similarity, 0.95 threshold, single-turn only); `Cache-Control: no-cache / no-store`; per-tenant namespaces; cached SSE replay |
| **Quotas** | Per-tenant requests/min token bucket (atomic Redis Lua) -> 429; tokens/day and USD/month budgets with atomic **reserve -> reconcile** -> 402 |
| **Cost** | Per-model price table (input / output / cache read / cache write), cost per request in every response, usage ledger (Postgres) and `GET /v1/usage` aggregation |
| **Observability** | Prometheus RED metrics per provider/model, TTFT, gateway overhead, cache hit ratio, breaker state, retries, failovers, spend; Grafana dashboard; structured logs with request ids; optional OpenTelemetry |
| **Security** | API keys stored only as peppered HMAC-SHA256; provider credentials only from env / secret store / cloud identity; PII + secret redaction on every log line; no prompt bodies in logs; body-size limit; strict schema |
| **Delivery** | Hexagonal architecture, 80 tests, ruff + mypy clean, multi-stage non-root Docker image, docker-compose stack, Kubernetes manifests (HPA, PDB, zone spread), GitHub Actions with Redis/Postgres integration tests and a load-test gate |

## Architecture

```mermaid
flowchart LR
    T1[Team services] -->|x-api-key| LB[Load balancer]
    LB --> G[Gateway replicas<br/>stateless]
    G <-->|rate limits, budgets,<br/>exact + semantic cache| R[(Redis)]
    G -->|usage ledger, batched| PG[(Postgres)]
    G -->|1st| A[Anthropic API]
    G -.->|failover| B[Amazon Bedrock]
    G -.->|failover| V[Google Vertex AI]
    G -.->|/metrics, OTLP| O[Prometheus / Grafana / Jaeger]
```

Request pipeline (`app/gateway.py`): **auth -> alias -> rate limit -> cache -> budget
reserve -> provider chain (retry, breaker, failover) -> cost + reconcile -> usage event ->
cache store**.

Design, sequence diagrams (normal, cache hit, failover, streaming), capacity estimate,
failure modes and security: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** ·
Decisions: [docs/adr](docs/adr) · Interview prep: [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)

## High-level design

### Main parts

| Part | What it is responsible for | Code |
|---|---|---|
| **Team apps** | Any internal service that wants an AI answer. It uses the same message format as Claude's own API. |  |
| **API layer** | Receives the request, finds out which team is calling and hands over to the core. | [`create_message`](app/api.py) |
| **Gateway core** | Runs every step in order: limits, cache, budget, provider, accounting. | [`Gateway.complete`](app/gateway.py) |
| **Limits and budgets** | Decides whether this team may make the call now, and reserves the money first. | [`BudgetManager`](app/quotas.py) |
| **Response cache** | Returns an earlier answer when the same question comes again. | [`ResponseCache`](app/cache.py) |
| **Provider adapters** | Turn the gateway's request into a real provider call, and errors into one common type. | [`ClaudeProvider`](app/providers/claude.py) |
| **Usage recorder** | Collects one event per request and saves them in the background. | [`UsageRecorder`](app/usage.py) |
| **Redis** | Lets several gateway copies share limits, budgets and cached answers. |  |
| **Claude** | The model that writes the answer. If the first platform fails, the next is tried. |  |
| **Postgres** | Stores what each team used and what it cost. |  |

### Layers

| Layer | Purpose | Where |
|---|---|---|
| Entry | Starts the app and receives web requests | [`app/main.py`](app/main.py), [`app/api.py`](app/api.py), [`app/security.py`](app/security.py) |
| Core pipeline | The order of steps for one request | [`app/gateway.py`](app/gateway.py), [`app/domain.py`](app/domain.py) |
| Policies | Rules the pipeline asks before and during a call | [`auth.py`](app/auth.py) [`quotas.py`](app/quotas.py) [`routing.py`](app/routing.py) [`reliability.py`](app/reliability.py) [`pricing.py`](app/pricing.py) |
| Storage and reuse | Remembering answers and usage | [`app/cache.py`](app/cache.py), [`app/embeddings.py`](app/embeddings.py), [`app/usage.py`](app/usage.py) |
| Providers | The only code that talks to a model | [`app/providers`](app/providers) |
| Wiring and settings | Reads settings and builds every part | [`app/container.py`](app/container.py), [`app/config.py`](app/config.py), [`app/observability.py`](app/observability.py) |
| Load testing | Measures speed against a fake provider | [`loadtest`](loadtest) |

## Low-level design

### Step by step: a normal request

1. FastAPI receives POST /v1/messages and checks the JSON against MessagesRequest. [`MessagesRequest`](app/domain.py)
2. get_tenant reads the API key and finds the team. [`get_tenant`](app/api.py)
3. create_message builds a RequestContext and calls the core. [`create_message`](app/api.py)
4. complete() asks _admit() to turn the alias (such as "fast") into real models, check the rate limit and look in the cache. [`Gateway._admit`](app/gateway.py)
5. If there is no cached answer, _reserve() sets aside the most this call could cost. [`Gateway._reserve`](app/gateway.py)
6. _with_failover() calls the first provider and handles retries. [`Gateway._with_failover`](app/gateway.py)
7. The Claude adapter makes the real call. [`ClaudeProvider.complete`](app/providers/claude.py)
8. _account() replaces the reserved amount with the real cost and records a usage event. [`Gateway._account`](app/gateway.py)
9. The answer is saved in the cache and returned with cost and provider details. [`Gateway._response`](app/gateway.py)

### Step by step: a provider that is down

1. _with_failover() asks the circuit breaker whether this provider may be called. [`CircuitBreaker.allow_request`](app/reliability.py)
2. The call fails. The adapter labels the error as worth retrying or not. [`_map_error`](app/providers/claude.py)
3. For a retryable error, the retry policy gives a random, growing wait time. [`RetryPolicy.delay_for`](app/reliability.py)
4. Each failure is counted. After enough in a row the breaker opens and calls stop for a while. [`CircuitBreaker.record_failure`](app/reliability.py)
5. The loop moves to the next provider in the list. [`Gateway._with_failover`](app/gateway.py)
6. If every provider fails, the caller gets a 503 error and the reserved budget is given back. [`Gateway._release`](app/gateway.py)

### Data

| Shape | Where | Meaning |
|---|---|---|
| `Tenant` | Key store | Team, role, requests per minute, daily token budget, monthly dollar budget |
| `MessagesRequest` | Request | Anthropic-style body. Unknown content blocks pass through unchanged |
| `GatewayInfo` | Response | Provider used, cache result, attempts, cost and times |
| `UsageEvent` | Postgres `usage_events` | One row per request, indexed by team and time |

Rate limits, budgets and cached answers sit in memory or in Redis, behind the same interface.

### Circuit breaker, one per provider

```mermaid
stateDiagram-v2
    [*] --> Closed
    Closed --> Open: 5 failures in a row
    Open --> HalfOpen: 10 s have passed
    HalfOpen --> Closed: test call works
    HalfOpen --> Open: test call fails
```

A bad request from the caller does not count as a failure, because the provider is healthy.

### Retry and failover rules

| Provider's answer | What happens |
|---|---|
| Overloaded, timeout, 5xx, 429 | Retry once, waiting `random(0, min(2 s, 0.1 s x 2^attempt))`, then the next provider |
| `Retry-After` longer than 5 s | Go to the next provider at once |
| 401, 403, 404 | The provider is misconfigured: next provider, no retry |
| Other 4xx | The request is wrong: returned to the caller, no failover |
| Stream already started | No retry, because the user has already seen part of the answer |

### Budget: reserve, then settle

`reserve()` checks the daily token budget and the monthly dollar budget **and takes the amount in one atomic step**. Checking first and adding later would let a hundred requests at the same moment all pass. After the call the real cost replaces the reservation; if the call failed, it is given back.

- `429` means too fast: wait and try again.
- `402` means the budget is used up: retrying does not help.

### Two caches

- **Exact:** the same request gets the saved answer for one hour.
- **Similar:** the question is embedded and must reach 0.95 similarity. Only single-turn text of up to 2,000 characters qualifies.

Every key and scope starts with the team, and the scope includes the alias and system prompt, so one team's answers do not leak to another.

## Design decisions

| Decision | Why |
|---|---|
| Reserve budget first, correct it later | Many requests run at once. Checking after the call would let them all overspend together |
| 402 for budget, 429 for speed | The caller can wait out a 429. A 402 means the money is gone, so retrying is pointless |
| A wait time with randomness | If every client retried at the same moment, they would knock the provider over again |
| No retry once streaming has begun | The user has already seen part of the answer, so starting again would repeat text |
| Aliases such as "smart" and "fast" | The platform team can change the model without any app changing its code |
| Storage behind small interfaces | Tests use memory; production uses Redis and Postgres. The core code is the same |

## Quick start

### 1. Offline (no Docker, no API keys)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                          # 80 tests in ~2 s
uvicorn app.main:app --reload      # http://localhost:8000/docs (fake provider)
python -m loadtest.run             # reproduce the benchmarks
```

Dev API keys (stored hashed in `config/api_keys.dev.json`): `dev-key-acme` (admin) and
`dev-key-globex` (member, 60 rpm, small budget). Mint real ones with
`python -m app.auth new --tenant <name> --team <team>`.

### 2. Calling real Claude

```bash
ant auth login                     # or: export ANTHROPIC_API_KEY=...
GW_PROVIDER_MODE=live uvicorn app.main:app
# optional failover targets
GW_BEDROCK_ENABLED=true GW_BEDROCK_REGION=us-east-1 ...   # AWS credential chain
GW_VERTEX_ENABLED=true GW_VERTEX_PROJECT_ID=my-project ... # gcloud ADC
```

### 3. Full stack with Docker

```bash
cp .env.example .env
docker compose up --build          # 2 gateway replicas + Redis + Postgres + Prometheus + Grafana + Jaeger
```

| URL | What |
|---|---|
| http://localhost:8000/docs | Gateway replica 1 (OpenAPI); replica 2 on :8001 |
| http://localhost:3000 | Grafana dashboard "LLM Gateway" |
| http://localhost:9090 | Prometheus |
| http://localhost:16686 | Jaeger traces |

## Benchmarks (measured)

Load test: `loadtest/run.py` (httpx + asyncio) against the gateway running in uvicorn
(1 worker) with the fake provider at 50 ms +/- 10 ms. Full methodology and raw JSON:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Scenario | Throughput | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|
| Gateway pipeline overhead (in-process) | - | **0.12 ms** | **0.30 ms** | - | - |
| Cache miss, 32 concurrent | 347 req/s | 92.4 ms | 115.3 ms | 128.4 ms | 0 |
| Exact-cache hit, 32 concurrent | **1,183 req/s** | **26.5 ms** | 30.3 ms | 47.4 ms | 0 |
| Streaming, 32 concurrent (TTFT p50 108 ms) | 282 req/s | 112.3 ms | 143.5 ms | 157.0 ms | 0 |
| Primary provider 100% failing (breaker open, failover) | 352 req/s | 89.8 ms | 113.9 ms | 163.3 ms | **0** |
| Max throughput, 0 ms provider, 64 concurrent | **1,202 req/s** | 52.5 ms | 58.0 ms | 74.3 ms | 0 |

> Measured on a Windows 11 ARM laptop (12 cores, Python 3.13, no uvloop) with the load
> generator on the same machine; expect higher absolute numbers on a Linux server. The
> robust takeaways: the gateway's own logic costs ~0.1 ms per request, a cache hit is
> 3.5x faster and free, and a full provider outage caused zero client errors.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/messages` | Messages API body: `{model, messages, max_tokens, system?, stream?, stop_sequences?, effort?, tools?, tool_choice?, thinking?, output_config?, temperature?, top_p?, top_k?, metadata?}`; any content block (text, image, document, tool_use, tool_result, thinking); JSON or SSE. Response adds `gateway: {provider, cache, attempts, cost_usd, latency_ms, ...}` |
| `GET` | `/v1/usage?tenant&from&to` | Usage and cost aggregated by model, plus budget consumption (admins may query other tenants) |
| `GET` | `/v1/models` | Aliases and their provider chains |
| `GET` | `/v1/admin/providers` | Circuit-breaker state per provider (admin) |
| `POST` | `/v1/admin/fake-providers/{name}` | Fault injection into fake providers (admin, never in prod) |
| `GET` | `/healthz` `/readyz` `/metrics` | Liveness, readiness (Redis/Postgres), Prometheus |

Errors use the Anthropic error shape: `400 invalid_request_error`, `401
authentication_error`, `402 budget_exceeded_error`, `403 permission_error`, `413`,
`429 rate_limit_error` (+`Retry-After`), `503 overloaded_error` (all providers failed).

### Examples

```bash
# Non-streaming
curl -s localhost:8000/v1/messages -H "x-api-key: dev-key-acme" -H "content-type: application/json" \
  -d '{"model":"fast","max_tokens":256,"messages":[{"role":"user","content":"What is a circuit breaker?"}]}'

# Same request again -> served from cache ("cache":"exact", "cost_usd":0)
# Force a fresh completion
curl -s localhost:8000/v1/messages -H "x-api-key: dev-key-acme" -H "Cache-Control: no-cache" \
  -H "content-type: application/json" \
  -d '{"model":"fast","max_tokens":256,"messages":[{"role":"user","content":"What is a circuit breaker?"}]}'

# Streaming (SSE, Anthropic event names; usage + cost arrive in the final message_delta)
curl -N localhost:8000/v1/messages -H "x-api-key: dev-key-acme" -H "content-type: application/json" \
  -d '{"model":"smart","max_tokens":512,"stream":true,"messages":[{"role":"user","content":"Explain backoff with jitter"}]}'

# Usage and cost for this month
curl -s "localhost:8000/v1/usage" -H "x-api-key: dev-key-acme"

# Chaos: make the primary fake provider fail, watch traffic fail over
curl -s -X POST localhost:8000/v1/admin/fake-providers/fake-primary \
  -H "x-api-key: dev-key-acme" -H "content-type: application/json" -d '{"error_rate":1.0}'
curl -s localhost:8000/v1/admin/providers -H "x-api-key: dev-key-acme"
```

The official Anthropic SDK works against the gateway too:

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://localhost:8000", api_key="dev-key-acme")
msg = client.messages.create(model="fast", max_tokens=256,
                             messages=[{"role": "user", "content": "Hello"}])
```

## Project layout

```
app/
  api.py            HTTP routes, auth dependency, SSE responses
  gateway.py        Request pipeline: cache, budgets, retries, breaker, failover, streaming
  routing.py        Alias -> ordered provider chain (JSON routing table)
  reliability.py    Retry policy (backoff + jitter) and circuit breaker
  providers/        Provider port, Claude adapter (Anthropic/Bedrock/Vertex), fake provider
  cache.py          Exact + semantic response cache (memory / Redis adapters)
  embeddings.py     Deterministic hashing embedder (Embedder port)
  quotas.py         Token bucket + budget reserve/reconcile (memory / Redis Lua adapters)
  pricing.py        Per-model price table and cost calculation
  usage.py          Usage ledger (memory / Postgres) + async batched recorder
  auth.py           HMAC-hashed API keys + key-minting CLI
  security.py       Body-size limit middleware, PII/secret log redaction
  observability.py  Prometheus metrics, structlog, OpenTelemetry
  container.py      Composition root (dependency injection)
  main.py           ASGI app, middleware, health/metrics
config/             Routing table example, hashed dev API keys
loadtest/           Async load test + committed benchmark results
migrations/         Usage ledger schema
tests/              Unit, API, adapter and integration tests
deploy/             Kubernetes, Prometheus, Grafana provisioning + dashboard
docs/               Architecture, benchmarks, ADRs, interview guide
```

## Configuration

Environment variables prefixed `GW_` (see `app/config.py` and `.env.example`). Key ones:
`GW_PROVIDER_MODE` (`fake`/`live`), `GW_ROUTES_FILE`, `GW_STATE_BACKEND`
(`memory`/`redis`), `GW_USAGE_BACKEND` (`memory`/`postgres`), `GW_SEMANTIC_THRESHOLD`,
`GW_BREAKER_FAILURE_THRESHOLD`, `GW_MAX_ATTEMPTS_PER_PROVIDER`, `GW_KEY_PEPPER`.

<details>
<summary>All 50 settings with their defaults</summary>

From [`app/config.py`](app/config.py):

| Environment variable | Default | Notes |
|---|---|---|
| `GW_ENV` | `dev` |  |
| `GW_SERVICE_NAME` | `llm-gateway` |  |
| `GW_PROVIDER_MODE` | `fake` |  |
| `GW_ROUTES_FILE` | `None` |  |
| `GW_BEDROCK_ENABLED` | `False` |  |
| `GW_BEDROCK_REGION` | `us-east-1` |  |
| `GW_VERTEX_ENABLED` | `False` |  |
| `GW_VERTEX_PROJECT_ID` | `None` |  |
| `GW_VERTEX_REGION` | `global` |  |
| `GW_ANTHROPIC_REFUSAL_FALLBACK` | `True` |  |
| `GW_FAKE_LATENCY_MS` | `50.0` |  |
| `GW_FAKE_JITTER_MS` | `10.0` |  |
| `GW_FAKE_ERROR_RATE` | `0.0` |  |
| `GW_FAKE_RATE_LIMIT_RATE` | `0.0` |  |
| `GW_FAKE_STREAM_CHUNK_MS` | `2.0` |  |
| `GW_FAKE_SEED` | `7` |  |
| `GW_FAULT_INJECTION_ENABLED` | `True` |  |
| `GW_MAX_ATTEMPTS_PER_PROVIDER` | `2` |  |
| `GW_BACKOFF_BASE_S` | `0.1` |  |
| `GW_BACKOFF_MAX_S` | `2.0` |  |
| `GW_MAX_RETRY_AFTER_S` | `5.0` | longer Retry-After => fail over instead of waiting |
| `GW_PROVIDER_TIMEOUT_S` | `60.0` | non-streaming attempt / stream time-to-first-event |
| `GW_STREAM_IDLE_TIMEOUT_S` | `30.0` |  |
| `GW_BREAKER_FAILURE_THRESHOLD` | `5` |  |
| `GW_BREAKER_COOLDOWN_S` | `10.0` |  |
| `GW_BREAKER_HALF_OPEN_MAX_CALLS` | `1` |  |
| `GW_STATE_BACKEND` | `memory` |  |
| `GW_USAGE_BACKEND` | `memory` |  |
| `GW_REDIS_URL` | `redis://localhost:6379/0` |  |
| `GW_REDIS_MAX_CONNECTIONS` | `100` |  |
| `GW_REDIS_POOL_TIMEOUT_S` | `5.0` |  |
| `GW_DATABASE_URL` | long, see the file |  |
| `GW_USAGE_FLUSH_INTERVAL_S` | `1.0` |  |
| `GW_USAGE_BATCH_SIZE` | `200` |  |
| `GW_CACHE_ENABLED` | `True` |  |
| `GW_CACHE_TTL_S` | `3600` |  |
| `GW_SEMANTIC_CACHE_ENABLED` | `True` |  |
| `GW_SEMANTIC_THRESHOLD` | `0.95` |  |
| `GW_SEMANTIC_MAX_ENTRIES_PER_SCOPE` | `1000` |  |
| `GW_SEMANTIC_MAX_PROMPT_CHARS` | `2000` |  |
| `GW_EMBEDDING_DIM` | `256` |  |
| `GW_DEFAULT_RPM` | `600` |  |
| `GW_DEFAULT_DAILY_TOKEN_BUDGET` | `5000000` |  |
| `GW_DEFAULT_MONTHLY_USD_BUDGET` | `500.0` |  |
| `GW_KEY_PEPPER` | a built-in value for development only. Set your own |  |
| `GW_API_KEYS_FILE` | `config/api_keys.dev.json` |  |
| `GW_MAX_REQUEST_BYTES` | `1000000` |  |
| `GW_LOG_PROMPTS` | `False` | never log prompt/response bodies unless explicitly enabled |
| `GW_OTEL_ENABLED` | `False` |  |
| `GW_OTEL_ENDPOINT` | `http://localhost:4317` |  |

</details>

## Built with

Python · FastAPI · Anthropic Python SDK (Claude API, Bedrock, Vertex) · Redis (Lua) ·
PostgreSQL · Prometheus · Grafana · OpenTelemetry · Docker · Kubernetes · GitHub Actions.

Design decisions are documented in `docs/`.

## Run in a dev container

Needs Docker Desktop and VS Code with the **Dev Containers** extension (or the `devcontainer` CLI).
Open the repo and choose **Reopen in Container**. It installs the dependencies and starts Postgres and Redis next to it, reachable on `localhost`, so the commands below work as-is:

```bash
pytest -q   # includes the integration tests against the real services
```

Ports forwarded to your machine: 8000. The same setup is built and tested in CI (`.github/workflows/devcontainer.yml`).

## Known limits

- Memory storage only works with one copy of the gateway. Use Redis when you run more than one, or each copy will have its own limits.
- The similar-question cache can return an answer to a slightly different question. It is limited to single-turn text and a high similarity score.
- Prices in pricing.py are typed in by hand. Update them when provider prices change.
- Token counts used for the budget reservation are estimates (about 4 characters per token). The real cost replaces them after the call.

## Glossary

| Word | Meaning |
|---|---|
| **Tenant** | One team that uses the gateway. Each has its own key, limits and budget |
| **Alias** | A friendly model name, such as "fast", that points to a real model |
| **Circuit breaker** | A switch that stops calling a provider that keeps failing, then tests it again later |
| **Failover** | Moving to the next provider when one does not work |
| **Token** | A small piece of text. Models charge per token |
| **SSE streaming** | Sending the answer in small pieces as it is written |

## License

MIT
