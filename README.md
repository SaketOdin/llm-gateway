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

## License

MIT
