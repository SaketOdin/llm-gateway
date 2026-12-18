"""Prometheus metrics, structured logging (with PII redaction) and optional OTel tracing.

Label cardinality: ``tenant`` appears only on the cost/token/quota counters (a
bounded set of internal teams). Never label by request id, user or prompt.
PromQL for every panel is in docs/ARCHITECTURE.md and deploy/grafana/.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import structlog
from prometheus_client import Counter, Gauge, Histogram

from app.reliability import BreakerState
from app.security import redact_processor

_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)

HTTP_REQUESTS = Counter("gateway_http_requests_total", "HTTP requests", ["route", "method", "status"])
REQUESTS = Counter(
    "gateway_requests_total", "Completed /v1/messages requests", ["alias", "provider", "status", "cache"]
)
REQUEST_LATENCY = Histogram(
    "gateway_request_seconds", "End-to-end /v1/messages latency", ["alias", "stream"],
    buckets=_LATENCY_BUCKETS,
)
PROVIDER_LATENCY = Histogram(
    "gateway_provider_seconds", "Latency of a single provider attempt", ["provider", "model", "outcome"],
    buckets=_LATENCY_BUCKETS,
)
TTFT = Histogram(
    "gateway_ttft_seconds", "Time to first token for streamed responses", ["provider", "model"],
    buckets=_LATENCY_BUCKETS,
)
GATEWAY_OVERHEAD = Histogram(
    "gateway_overhead_seconds", "Gateway time excluding the upstream provider call",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)
CACHE_LOOKUPS = Counter("gateway_cache_lookups_total", "Response cache lookups", ["result"])
BREAKER_STATE = Gauge(
    "gateway_circuit_state", "Circuit breaker state (0=closed, 1=half-open, 2=open)", ["provider"]
)
BREAKER_TRANSITIONS = Counter(
    "gateway_circuit_transitions_total", "Circuit breaker transitions", ["provider", "to"]
)
RETRIES = Counter("gateway_retries_total", "Retries against the same provider", ["provider", "reason"])
FAILOVERS = Counter("gateway_failovers_total", "Failovers to the next provider", ["alias", "from_provider"])
TOKENS = Counter("gateway_tokens_total", "Tokens processed", ["tenant", "model", "direction"])
COST = Counter("gateway_cost_usd_total", "Spend in USD", ["tenant", "model"])
RATE_LIMITED = Counter("gateway_rate_limited_total", "Requests rejected by the rate limiter", ["tenant"])
BUDGET_REJECTED = Counter(
    "gateway_budget_rejected_total", "Requests rejected by budget", ["tenant", "reason"]
)


try:  # optional dependency: spans are no-ops unless the `otel` extra is installed
    from opentelemetry import trace as _otel_trace

    _tracer: Any = _otel_trace.get_tracer("llm-gateway")
except ImportError:  # pragma: no cover - depends on installed extras
    _tracer = None


@contextmanager
def span(name: str, **attributes: str | int | float) -> Iterator[None]:
    """Child span around a unit of work (provider attempt, cache lookup)."""
    if _tracer is None:
        yield
        return
    with _tracer.start_as_current_span(name, attributes=attributes):
        yield


def on_breaker_transition(provider: str, state: BreakerState) -> None:
    BREAKER_STATE.labels(provider).set(state.value)
    BREAKER_TRANSITIONS.labels(provider, state.name.lower()).inc()


def configure_logging(env: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    renderer: Any = (
        structlog.processors.JSONRenderer()
        if env == "prod"
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            redact_processor,
            renderer,
        ]
    )


def configure_tracing(app: Any, service_name: str, endpoint: str) -> None:
    """Export traces over OTLP (Jaeger/Tempo). Requires the ``otel`` extra."""
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app)
