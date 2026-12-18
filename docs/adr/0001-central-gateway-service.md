# ADR 0001: Run the gateway as a central service, not a library or sidecar

**Status:** Accepted

## Context
Many internal services call LLMs. We need one place for provider credentials, model
routing, retries/failover, caching, per-team budgets and cost attribution, and we want
to change models or providers without every team redeploying.

## Options
1. **Client library** linked into each service.
2. **Sidecar** proxy deployed next to each service.
3. **Central gateway service** (stateless replicas behind a load balancer).

## Decision
Option 3, exposing the Anthropic Messages API shape so existing SDK clients only change
their base URL and API key.

## Consequences
* (+) Provider keys live in one deployment; teams get revocable gateway keys instead.
* (+) Global view: budgets, cache hit rate and cost per team are computed in one place.
* (+) Model upgrades and provider changes are a routing-table change, not N deploys.
* (-) An extra network hop. Measured in-process pipeline cost is ~0.1 ms p50
  (docs/BENCHMARKS.md); the network hop in-region is ~1 ms - noise against 1-30 s LLM calls.
* (-) A shared dependency that must be highly available: stateless replicas across zones,
  HPA + PDB (deploy/k8s), shared state in managed Redis (ADR 0002).
* (-) A noisy tenant can affect others: mitigated by per-tenant rate limits and budgets.
