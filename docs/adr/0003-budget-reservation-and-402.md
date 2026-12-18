# ADR 0003: Reserve worst-case budget before the call; reject with 402

**Status:** Accepted

## Context
Tenants have token-per-day and dollar-per-month budgets. Actual usage is only known after
the provider responds, yet the spend decision must be made before. With many concurrent
requests, "check current spend, add actual later" lets every in-flight request pass the
check and overshoot without bound.

## Decision
**Reserve -> reconcile.** Before calling a provider, atomically reserve
`estimated_input_tokens + max_tokens` and that worst case priced at the most expensive
model in the alias's failover chain. After the call, add `actual - reserved` (usually
negative); on failure, release the whole reservation. Cache hits reserve nothing.

When the reservation doesn't fit, respond **402 Payment Required** with
`type: budget_exceeded_error` and `Retry-After` set to the seconds until the window resets.

## Why 402 and not 429 / 403
* **429** means "slow down and retry soon"; SDKs (including Anthropic's) retry 429s
  automatically, so a budget that resets in 9 hours would be hammered by retry loops.
* **403** means the credential lacks permission - misleading, and it pages the wrong team.
* **402** is not auto-retried by common clients and says exactly what happened: a
  billing/quota decision. Rate limiting keeps 429.

## Consequences
* (+) Zero overspend under any concurrency.
* (-) Conservative near the limit: a request can be rejected even if its actual cost would
  have fit. The error message tells callers to lower `max_tokens`.
* (-) Large `max_tokens` values hold budget while in flight (released on completion).
* Alternative considered: reserve a p90 output estimate per alias - fewer false rejections,
  bounded (not zero) overspend. Kept as a per-tenant option on the roadmap.
