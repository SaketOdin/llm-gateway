"""Gateway core: the request pipeline for POST /v1/messages.

    resolve alias -> rate limit -> cache lookup -> budget reserve
      -> provider chain (retry w/ backoff, circuit breaker, failover)
      -> cost + budget reconcile -> usage event -> cache store -> response

Everything here depends only on ports (Provider, RateLimiter, BudgetStore, caches,
UsageStore), so the whole pipeline is unit-tested with in-memory adapters and the
fake provider.

Streaming rule: retries and failover are allowed only until the first byte has been
sent to the client. We pull the first event from the provider *before* returning the
HTTP response, so early failures still get a clean retry or a proper status code.
Once bytes are on the wire we never retry: a second provider would produce a
different completion and the client would receive a spliced, incoherent answer (and
we would pay twice). Mid-stream failures end the stream with an SSE ``error`` event.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import random
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

import structlog

from app.cache import CachedCompletion, CacheDirectives, ResponseCache
from app.config import Settings
from app.domain import (
    BudgetExceeded,
    GatewayInfo,
    MessagesRequest,
    MessagesResponse,
    RateLimited,
    ResponseBlock,
    Tenant,
    UpstreamError,
    UpstreamUnavailable,
    Usage,
    UsageEvent,
)
from app.observability import (
    BUDGET_REJECTED,
    CACHE_LOOKUPS,
    COST,
    FAILOVERS,
    GATEWAY_OVERHEAD,
    PROVIDER_LATENCY,
    RATE_LIMITED,
    REQUEST_LATENCY,
    REQUESTS,
    RETRIES,
    TOKENS,
    TTFT,
    span,
)
from app.pricing import cost_usd, estimate_cost_usd
from app.providers.base import (
    BlockDelta,
    BlockStart,
    BlockStop,
    Provider,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    StreamEnd,
    StreamEvent,
    TextDelta,
)
from app.quotas import BudgetLimits, BudgetManager, RateLimiter, Reservation
from app.reliability import CircuitBreaker, RetryPolicy
from app.routing import RouteTarget, RoutingTable, canonical_model
from app.usage import UsageRecorder

log = structlog.get_logger()
T = TypeVar("T")

CACHEABLE_STOP_REASONS = {"end_turn", "stop_sequence", "max_tokens"}
# Provider misconfiguration (bad credentials, model not enabled in this region):
# useless to retry on the same provider, but the next provider may well work.
FAILOVER_STATUSES = {401, 403, 404}


@dataclass
class RequestContext:
    tenant: Tenant
    request_id: str
    directives: CacheDirectives = field(default_factory=CacheDirectives)
    started: float = field(default_factory=time.perf_counter)


@dataclass
class Timing:
    upstream_s: float = 0.0  # time spent waiting on provider attempts
    backoff_s: float = 0.0  # deliberate retry sleeps
    attempts: int = 0


def _sse(event: str, data: dict[str, object]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def _replay_block(index: int, block: dict[str, Any]) -> list[bytes]:
    """SSE frames for one cached block. Text streams as a delta (as clients expect); any other
    block arrives complete in its start event, which SDKs accumulate as-is."""
    if block.get("type") == "text":
        return [
            _sse("content_block_start", {"type": "content_block_start", "index": index,
                                         "content_block": {"type": "text", "text": ""}}),
            _sse("content_block_delta", {"type": "content_block_delta", "index": index,
                                         "delta": {"type": "text_delta", "text": block.get("text", "")}}),
            _sse("content_block_stop", {"type": "content_block_stop", "index": index}),
        ]
    return [
        _sse("content_block_start", {"type": "content_block_start", "index": index, "content_block": block}),
        _sse("content_block_stop", {"type": "content_block_stop", "index": index}),
    ]


class Gateway:
    def __init__(
        self,
        settings: Settings,
        routing: RoutingTable,
        providers: dict[str, Provider],
        breakers: dict[str, CircuitBreaker],
        retry: RetryPolicy,
        cache: ResponseCache,
        limiter: RateLimiter,
        budgets: BudgetManager,
        recorder: UsageRecorder,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.settings = settings
        self.routing = routing
        self.providers = providers
        self.breakers = breakers
        self.retry = retry
        self.cache = cache
        self.limiter = limiter
        self.budgets = budgets
        self.recorder = recorder
        self._sleep = sleep
        self._rng = rng

    # ================================================================ admission

    async def _rate_limit(self, tenant: Tenant) -> None:
        rpm = tenant.rpm or self.settings.default_rpm
        allowed, retry_after = await self.limiter.allow(tenant.tenant_id, rpm)
        if not allowed:
            RATE_LIMITED.labels(tenant.tenant_id).inc()
            raise RateLimited(
                f"rate limit of {rpm} requests/minute exceeded",
                headers={"Retry-After": str(max(1, round(retry_after + 0.5)))},
            )

    def _limits(self, tenant: Tenant) -> BudgetLimits:
        return BudgetLimits(
            daily_tokens=(
                tenant.daily_token_budget
                if tenant.daily_token_budget is not None
                else self.settings.default_daily_token_budget
            ),
            monthly_usd=(
                tenant.monthly_usd_budget
                if tenant.monthly_usd_budget is not None
                else self.settings.default_monthly_usd_budget
            ),
        )

    async def _reserve(self, tenant: Tenant, req: MessagesRequest, targets: list[RouteTarget]) -> Reservation:
        est_in = req.estimated_input_tokens()
        # Reserve against the most expensive model in the chain: failover may land there.
        est_cost = max(estimate_cost_usd(t.model, est_in, req.max_tokens) for t in targets)
        decision = await self.budgets.reserve(
            tenant.tenant_id, est_in + req.max_tokens, est_cost, self._limits(tenant)
        )
        if not decision.allowed or decision.reservation is None:
            BUDGET_REJECTED.labels(tenant.tenant_id, decision.reason or "unknown").inc()
            what = "daily token" if decision.reason == "daily_tokens" else "monthly USD"
            raise BudgetExceeded(
                f"{what} budget exhausted for tenant '{tenant.tenant_id}' "
                f"(this request would need up to {est_in + req.max_tokens} tokens / ${est_cost:.4f}); "
                "lower max_tokens or wait for the budget window to reset",
                headers={"Retry-After": str(decision.retry_after_s)},
            )
        return decision.reservation

    async def _admit(
        self, ctx: RequestContext, req: MessagesRequest
    ) -> tuple[list[RouteTarget], CachedCompletion | None, str]:
        targets = self.routing.resolve(req.model)
        await self._rate_limit(ctx.tenant)
        if not ctx.directives.read:
            CACHE_LOOKUPS.labels("bypass").inc()
            return targets, None, "bypass"
        with span("cache.lookup"):
            result, cached, _score = await self.cache.lookup(ctx.tenant.tenant_id, req)
        CACHE_LOOKUPS.labels(result).inc()
        return targets, cached, result

    # ================================================================ providers

    def _provider_request(self, req: MessagesRequest, target: RouteTarget) -> ProviderRequest:
        return ProviderRequest(
            model=target.model,
            system=req.system_wire(),
            # Text-only turns are sent as plain strings (as before); anything else keeps its blocks.
            messages=[{"role": m.role, "content": m.text()} if m.is_text_only() else m.wire()
                      for m in req.messages],
            max_tokens=req.max_tokens,
            stop_sequences=req.stop_sequences,
            settings=req.model_settings(),  # includes output_config (and effort inside it)
        )

    async def _with_failover(
        self,
        alias: str,
        req: MessagesRequest,
        targets: list[RouteTarget],
        timing: Timing,
        call: Callable[[Provider, ProviderRequest], Awaitable[T]],
    ) -> tuple[T, RouteTarget]:
        """Walk the provider chain with retries, breakers and failover.

        Returns the first successful result. Raises ``UpstreamError`` for a client
        error (no failover: every provider would reject it) or
        ``UpstreamUnavailable`` when the chain is exhausted.
        """
        errors: list[str] = []
        for idx, target in enumerate(targets):
            breaker = self.breakers[target.provider]
            provider = self.providers[target.provider]
            preq = self._provider_request(req, target)
            model_label = canonical_model(target.model)
            for attempt in range(self.retry.max_attempts):
                if not breaker.allow_request():
                    errors.append(f"{target.provider}: circuit open")
                    break
                timing.attempts += 1
                t0 = time.perf_counter()
                err: ProviderError
                try:
                    with span("provider.attempt", provider=target.provider, model=target.model,
                              attempt=attempt):
                        result = await asyncio.wait_for(
                            call(provider, preq), self.settings.provider_timeout_s
                        )
                except TimeoutError:
                    err = ProviderError(f"{target.provider}: timeout", retryable=True)
                except ProviderError as exc:
                    err = exc
                else:
                    elapsed = time.perf_counter() - t0
                    timing.upstream_s += elapsed
                    breaker.record_success()
                    PROVIDER_LATENCY.labels(target.provider, model_label, "ok").observe(elapsed)
                    return result, target
                elapsed = time.perf_counter() - t0
                timing.upstream_s += elapsed
                PROVIDER_LATENCY.labels(target.provider, model_label, "error").observe(elapsed)
                errors.append(str(err))
                log.warning("provider_error", provider=target.provider, status=err.status,
                            retryable=err.retryable, attempt=attempt)

                if not err.retryable and err.status not in FAILOVER_STATUSES:
                    breaker.release()  # the provider is healthy; the request is bad
                    raise UpstreamError(
                        f"provider rejected the request: {err}", status_code=err.status or 400
                    )
                breaker.record_failure()
                if not err.retryable:
                    break  # misconfigured provider: fail over immediately
                delay = self.retry.delay_for(attempt, err.retry_after, self._rng)
                if delay is None:
                    break
                RETRIES.labels(target.provider, str(err.status or "timeout")).inc()
                timing.backoff_s += delay
                await self._sleep(delay)
            if idx < len(targets) - 1:
                FAILOVERS.labels(alias, target.provider).inc()
                log.info("failover", alias=alias, from_provider=target.provider,
                         to_provider=targets[idx + 1].provider)
        raise UpstreamUnavailable(
            "all providers failed for alias '" + alias + "': " + "; ".join(errors[-4:]),
            headers={"Retry-After": "1"},
        )

    # ================================================================ accounting

    async def _account(
        self,
        ctx: RequestContext,
        req: MessagesRequest,
        reservation: Reservation | None,
        *,
        model: str,
        provider: str,
        usage: Usage,
        cache: str,
        status: str,
        latency_s: float,
    ) -> float:
        cost = cost_usd(model, usage) if cache in ("miss", "bypass") else 0.0
        if reservation is not None:
            await self.budgets.reconcile(reservation, usage.total_tokens, cost)
        tenant = ctx.tenant.tenant_id
        canon = canonical_model(model)
        if cost:
            COST.labels(tenant, canon).inc(cost)
            TOKENS.labels(tenant, canon, "input").inc(usage.input_tokens + usage.cache_read_input_tokens
                                                     + usage.cache_creation_input_tokens)
            TOKENS.labels(tenant, canon, "output").inc(usage.output_tokens)
        billed = usage if cache in ("miss", "bypass") else Usage()
        self.recorder.record(
            UsageEvent(
                request_id=ctx.request_id, tenant_id=tenant, team=ctx.tenant.team, alias=req.model,
                model=canon, provider=provider, input_tokens=billed.input_tokens,
                output_tokens=billed.output_tokens, cache_read_tokens=billed.cache_read_input_tokens,
                cache_write_tokens=billed.cache_creation_input_tokens, cost_usd=cost,
                latency_ms=latency_s * 1000, cache=cache, status=status,
            )
        )
        return cost

    async def _release(self, reservation: Reservation) -> None:
        await self.budgets.reconcile(reservation, 0, 0.0)

    def _observe(self, ctx: RequestContext, req: MessagesRequest, provider: str, status: str,
                 cache: str, timing: Timing, stream: bool) -> float:
        total = time.perf_counter() - ctx.started
        REQUESTS.labels(req.model, provider, status, cache).inc()
        REQUEST_LATENCY.labels(req.model, str(stream).lower()).observe(total)
        GATEWAY_OVERHEAD.observe(max(0.0, total - timing.upstream_s - timing.backoff_s))
        return total

    # ================================================================ non-streaming

    async def complete(self, ctx: RequestContext, req: MessagesRequest) -> MessagesResponse:
        targets, cached, cache_result = await self._admit(ctx, req)
        timing = Timing()
        if cached is not None:
            total = self._observe(ctx, req, "cache", "ok", cache_result, timing, stream=False)
            await self._account(ctx, req, None, model=cached.model, provider="cache", usage=Usage(),
                                cache=cache_result, status="ok", latency_s=total)
            return self._response(ctx, req, cached, "cache", cache_result, timing, 0.0, total)

        reservation = await self._reserve(ctx.tenant, req, targets)
        try:
            resp, target = await self._with_failover(
                req.model, req, targets, timing, lambda p, preq: p.complete(preq)
            )
        except Exception:
            await self._release(reservation)
            self._observe(ctx, req, "none", "error", cache_result, timing, stream=False)
            raise

        completion = self._to_cached(resp, target.provider)
        total = self._observe(ctx, req, target.provider, "ok", cache_result, timing, stream=False)
        cost = await self._account(ctx, req, reservation, model=resp.model, provider=target.provider,
                                   usage=resp.usage, cache=cache_result, status="ok", latency_s=total)
        if ctx.directives.write and resp.stop_reason in CACHEABLE_STOP_REASONS:
            await self.cache.store(ctx.tenant.tenant_id, req, completion)
        return self._response(ctx, req, completion, target.provider, cache_result, timing, cost, total,
                              usage=resp.usage, message_id=resp.id)

    @staticmethod
    def _to_cached(resp: ProviderResponse, provider: str) -> CachedCompletion:
        return CachedCompletion(
            text=resp.text, model=resp.model, provider=provider, stop_reason=resp.stop_reason,
            input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens,
            content=resp.content,
        )

    def _response(
        self, ctx: RequestContext, req: MessagesRequest, c: CachedCompletion, provider: str,
        cache: str, timing: Timing, cost: float, total_s: float,
        usage: Usage | None = None, message_id: str | None = None,
    ) -> MessagesResponse:
        return MessagesResponse(
            id=message_id or f"msg_gw_{uuid.uuid4().hex[:20]}",
            model=c.model,
            content=[ResponseBlock(**b) for b in c.blocks()],
            stop_reason=c.stop_reason,
            usage=usage or Usage(input_tokens=c.input_tokens, output_tokens=c.output_tokens),
            gateway=GatewayInfo(
                alias=req.model, provider=provider, cache=cache,  # type: ignore[arg-type]
                attempts=timing.attempts, cost_usd=cost, latency_ms=round(total_s * 1000, 3),
                provider_latency_ms=round(timing.upstream_s * 1000, 3), request_id=ctx.request_id,
            ),
        )

    # ================================================================ streaming

    async def stream(self, ctx: RequestContext, req: MessagesRequest) -> AsyncIterator[bytes]:
        """Do all admission work and obtain the first provider event, then return
        the SSE byte iterator. Errors raised here become normal HTTP errors."""
        targets, cached, cache_result = await self._admit(ctx, req)
        if cached is not None:
            return self._replay_cached(ctx, req, cached, cache_result)

        reservation = await self._reserve(ctx.tenant, req, targets)
        timing = Timing()

        async def open_stream(provider: Provider, preq: ProviderRequest) -> tuple[
            AsyncIterator[StreamEvent], StreamEvent, float
        ]:
            t0 = time.perf_counter()
            iterator = provider.stream(preq).__aiter__()
            try:
                first = await iterator.__anext__()
            except StopAsyncIteration as exc:
                raise ProviderError(f"{provider.name}: empty stream", retryable=True) from exc
            return iterator, first, time.perf_counter() - t0

        try:
            (iterator, first, ttft), target = await self._with_failover(
                req.model, req, targets, timing, open_stream
            )
        except Exception:
            await self._release(reservation)
            self._observe(ctx, req, "none", "error", cache_result, timing, stream=True)
            raise
        TTFT.labels(target.provider, canonical_model(target.model)).observe(ttft)
        return self._relay(ctx, req, target, iterator, first, reservation, timing, cache_result)

    async def _relay(
        self, ctx: RequestContext, req: MessagesRequest, target: RouteTarget,
        iterator: AsyncIterator[StreamEvent], first: StreamEvent, reservation: Reservation,
        timing: Timing, cache_result: str,
    ) -> AsyncIterator[bytes]:
        message_id = f"msg_gw_{uuid.uuid4().hex[:20]}"
        # Providers either emit block events (Claude: text, tool_use, thinking at their own indexes)
        # or bare TextDelta for one implicit text block at index 0 (the fake provider).
        implicit_open = False
        streamed_chars = 0  # all generated output seen (text, tool input JSON, thinking), for partial billing
        parts: list[str] = []
        end: StreamEnd | None = None
        stream_started = time.perf_counter()
        try:  # covers the first yield too: a client may leave right after it, with the budget reserved
            yield _sse("message_start", {"type": "message_start", "message": {
                "id": message_id, "type": "message", "role": "assistant", "model": target.model,
                "content": [], "stop_reason": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})
            event: StreamEvent | None = first
            while event is not None:
                if isinstance(event, TextDelta):
                    if not implicit_open:
                        implicit_open = True
                        yield _sse("content_block_start", {"type": "content_block_start", "index": 0,
                                                           "content_block": {"type": "text", "text": ""}})
                    parts.append(event.text)
                    streamed_chars += len(event.text)
                    yield _sse("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                       "delta": {"type": "text_delta", "text": event.text}})
                elif isinstance(event, BlockStart):
                    yield _sse("content_block_start", {"type": "content_block_start", "index": event.index,
                                                       "content_block": event.block})
                elif isinstance(event, BlockDelta):
                    if event.delta.get("type") == "text_delta":
                        parts.append(str(event.delta.get("text", "")))
                    streamed_chars += sum(len(str(event.delta.get(k, "")))
                                          for k in ("text", "partial_json", "thinking"))
                    yield _sse("content_block_delta", {"type": "content_block_delta", "index": event.index,
                                                       "delta": event.delta})
                elif isinstance(event, BlockStop):
                    yield _sse("content_block_stop", {"type": "content_block_stop", "index": event.index})
                else:
                    end = event
                    break
                try:
                    event = await asyncio.wait_for(iterator.__anext__(), self.settings.stream_idle_timeout_s)
                except StopAsyncIteration:
                    event = None
        except (ProviderError, TimeoutError) as exc:
            # Bytes already sent: do NOT retry or fail over (see module docstring).
            self.breakers[target.provider].record_failure()
            log.warning("stream_failed_mid_flight", provider=target.provider, error=str(exc))
            yield _sse("error", {"type": "error", "error": {
                "type": "overloaded_error", "message": "upstream stream interrupted; partial response"}})
        finally:
            timing.upstream_s += time.perf_counter() - stream_started
            if end is None:
                # Mid-stream failure or client disconnect: stop upstream generation and bill
                # what we can estimate (input estimate + ~4 chars/token of all output received).
                aclose = getattr(iterator, "aclose", None)
                if aclose is not None:
                    with contextlib.suppress(Exception):
                        await aclose()
                partial = Usage(input_tokens=req.estimated_input_tokens(),
                                output_tokens=max(1, streamed_chars // 4))
                total = self._observe(ctx, req, target.provider, "partial", cache_result, timing, True)
                await self._account(ctx, req, reservation, model=target.model, provider=target.provider,
                                    usage=partial, cache=cache_result, status="partial", latency_s=total)

        if end is not None:
            total = self._observe(ctx, req, target.provider, "ok", cache_result, timing, stream=True)
            cost = await self._account(ctx, req, reservation, model=end.model, provider=target.provider,
                                       usage=end.usage, cache=cache_result, status="ok", latency_s=total)
            if ctx.directives.write and end.stop_reason in CACHEABLE_STOP_REASONS:
                await self.cache.store(ctx.tenant.tenant_id, req, CachedCompletion(
                    text="".join(parts), model=end.model, provider=target.provider,
                    stop_reason=end.stop_reason, input_tokens=end.usage.input_tokens,
                    output_tokens=end.usage.output_tokens, content=end.content))
            if implicit_open:
                yield _sse("content_block_stop", {"type": "content_block_stop", "index": 0})
            yield _sse("message_delta", {
                "type": "message_delta", "delta": {"stop_reason": end.stop_reason},
                "usage": end.usage.model_dump(),
                "gateway": {"alias": req.model, "provider": target.provider, "model": end.model,
                            "cache": cache_result, "attempts": timing.attempts, "cost_usd": cost,
                            "latency_ms": round(total * 1000, 3), "request_id": ctx.request_id}})
            yield _sse("message_stop", {"type": "message_stop"})

    async def _replay_cached(
        self, ctx: RequestContext, req: MessagesRequest, c: CachedCompletion, cache_result: str
    ) -> AsyncIterator[bytes]:
        timing = Timing()
        total = self._observe(ctx, req, "cache", "ok", cache_result, timing, stream=True)
        await self._account(ctx, req, None, model=c.model, provider="cache", usage=Usage(),
                            cache=cache_result, status="ok", latency_s=total)
        yield _sse("message_start", {"type": "message_start", "message": {
            "id": f"msg_gw_{uuid.uuid4().hex[:20]}", "type": "message", "role": "assistant",
            "model": c.model, "content": [], "stop_reason": None,
            "usage": {"input_tokens": 0, "output_tokens": 0}}})
        for index, block in enumerate(c.blocks()):
            for frame in _replay_block(index, block):
                yield frame
        yield _sse("message_delta", {
            "type": "message_delta", "delta": {"stop_reason": c.stop_reason},
            "usage": {"input_tokens": c.input_tokens, "output_tokens": c.output_tokens},
            "gateway": {"alias": req.model, "provider": "cache", "model": c.model, "cache": cache_result,
                        "attempts": 0, "cost_usd": 0.0, "latency_ms": round(total * 1000, 3),
                        "request_id": ctx.request_id}})
        yield _sse("message_stop", {"type": "message_stop"})
