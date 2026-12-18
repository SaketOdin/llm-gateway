-- Usage / cost ledger. Append-only; aggregated by GET /v1/usage.
CREATE TABLE IF NOT EXISTS usage_events (
    id                 BIGSERIAL PRIMARY KEY,
    request_id         TEXT        NOT NULL,
    tenant_id          TEXT        NOT NULL,
    team               TEXT        NOT NULL,
    alias              TEXT        NOT NULL,
    model              TEXT        NOT NULL,
    provider           TEXT        NOT NULL,
    input_tokens       INTEGER     NOT NULL DEFAULT 0,
    output_tokens      INTEGER     NOT NULL DEFAULT 0,
    cache_read_tokens  INTEGER     NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER     NOT NULL DEFAULT 0,
    cost_usd           NUMERIC(14, 8) NOT NULL DEFAULT 0,
    latency_ms         REAL        NOT NULL DEFAULT 0,
    cache              TEXT        NOT NULL DEFAULT 'miss',
    status             TEXT        NOT NULL DEFAULT 'ok',
    ts                 TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Every query is "one tenant, one time range": a composite index serves it directly.
CREATE INDEX IF NOT EXISTS usage_events_tenant_ts ON usage_events (tenant_id, ts);

-- At scale: partition by month (PARTITION BY RANGE (ts)) and roll up into a daily
-- summary table; see docs/ARCHITECTURE.md.
