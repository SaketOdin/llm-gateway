"""Composition root: the only place that knows which concrete adapters are in use.

Settings select adapters (memory vs Redis/Postgres, fake vs Claude providers); every
other module depends only on ports. Tests build the same graph with in-memory
adapters, so they exercise the real pipeline without any infrastructure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from redis.asyncio import BlockingConnectionPool, Redis

from app.auth import KeyStore
from app.cache import (
    KVCache,
    MemoryKVCache,
    MemorySemanticIndex,
    RedisKVCache,
    RedisSemanticIndex,
    ResponseCache,
    SemanticIndex,
)
from app.config import Settings
from app.embeddings import HashingEmbedder
from app.gateway import Gateway
from app.observability import BREAKER_STATE, on_breaker_transition
from app.providers.base import Provider
from app.providers.claude import build_claude_provider
from app.providers.fake import FakeFaults, FakeProvider
from app.quotas import (
    BudgetManager,
    BudgetStore,
    MemoryBudgetStore,
    MemoryTokenBucket,
    RateLimiter,
    RedisBudgetStore,
    RedisTokenBucket,
)
from app.reliability import CircuitBreaker, RetryPolicy
from app.routing import RoutingTable, load_routing_table
from app.usage import MemoryUsageStore, PostgresUsageStore, UsageRecorder, UsageStore


@dataclass
class Container:
    settings: Settings
    routing: RoutingTable
    providers: dict[str, Provider]
    breakers: dict[str, CircuitBreaker]
    keys: KeyStore
    cache: ResponseCache
    limiter: RateLimiter
    budgets: BudgetManager
    recorder: UsageRecorder
    gateway: Gateway
    redis: Redis | None = None

    async def start(self) -> None:
        await self.recorder.start()

    async def close(self) -> None:
        await self.recorder.close()
        for provider in self.providers.values():
            await provider.close()
        if self.redis is not None:
            await self.redis.aclose()


def build_provider(name: str, spec: dict[str, Any], settings: Settings) -> Provider:
    kind = spec["type"]
    if kind == "fake":
        faults = FakeFaults(
            latency_ms=spec.get("latency_ms", settings.fake_latency_ms),
            jitter_ms=spec.get("jitter_ms", settings.fake_jitter_ms),
            error_rate=spec.get("error_rate", 0.0),
            rate_limit_rate=spec.get("rate_limit_rate", 0.0),
            stream_chunk_ms=spec.get("stream_chunk_ms", settings.fake_stream_chunk_ms),
        )
        return FakeProvider(name, faults, seed=settings.fake_seed)
    if kind in ("anthropic", "bedrock", "vertex"):
        return build_claude_provider(
            kind,
            name=name,
            timeout_s=settings.provider_timeout_s,
            refusal_fallback=settings.anthropic_refusal_fallback,
            aws_region=spec.get("region", settings.bedrock_region),
            gcp_project_id=spec.get("project_id", settings.vertex_project_id),
            gcp_region=spec.get("region", settings.vertex_region),
        )
    raise ValueError(f"unknown provider type '{kind}' for provider '{name}'")


def build_container(
    settings: Settings,
    *,
    providers: dict[str, Provider] | None = None,
    routing: RoutingTable | None = None,
    usage_store: UsageStore | None = None,
) -> Container:
    settings.validate_for_prod()
    routing = routing or load_routing_table(settings)
    providers = providers or {
        name: build_provider(name, spec, settings) for name, spec in routing.providers.items()
    }
    breakers = {
        name: CircuitBreaker(
            name,
            failure_threshold=settings.breaker_failure_threshold,
            cooldown_s=settings.breaker_cooldown_s,
            half_open_max_calls=settings.breaker_half_open_max_calls,
            on_transition=on_breaker_transition,
        )
        for name in providers
    }
    for name in providers:
        BREAKER_STATE.labels(name).set(0)

    # BlockingConnectionPool makes callers wait for a free connection under load instead of
    # failing with MaxConnectionsError (redis-py's default pool raises once it is exhausted).
    redis = (
        Redis(
            connection_pool=BlockingConnectionPool.from_url(
                settings.redis_url,
                max_connections=settings.redis_max_connections,
                timeout=settings.redis_pool_timeout_s,
            )
        )
        if settings.state_backend == "redis"
        else None
    )
    embedder = HashingEmbedder(settings.embedding_dim)
    kv: KVCache
    semantic: SemanticIndex | None
    limiter: RateLimiter
    budget_store: BudgetStore
    if redis is not None:
        kv = RedisKVCache(redis)
        semantic = RedisSemanticIndex(redis, settings.semantic_max_entries_per_scope)
        limiter = RedisTokenBucket(redis)
        budget_store = RedisBudgetStore(redis)
    else:
        kv = MemoryKVCache()
        semantic = MemorySemanticIndex(settings.semantic_max_entries_per_scope)
        limiter = MemoryTokenBucket()
        budget_store = MemoryBudgetStore()

    cache = ResponseCache(
        kv,
        semantic if settings.semantic_cache_enabled else None,
        embedder,
        ttl_s=settings.cache_ttl_s,
        threshold=settings.semantic_threshold,
        max_prompt_chars=settings.semantic_max_prompt_chars,
        enabled=settings.cache_enabled,
        # Fake and live answers must never share entries (same aliases, same Redis).
        namespace=settings.provider_mode,
    )
    store: UsageStore = usage_store or (
        PostgresUsageStore(settings.database_url)
        if settings.usage_backend == "postgres"
        else MemoryUsageStore()
    )
    recorder = UsageRecorder(store, settings.usage_flush_interval_s, settings.usage_batch_size)
    budgets = BudgetManager(budget_store)
    retry = RetryPolicy(
        max_attempts=settings.max_attempts_per_provider,
        base_s=settings.backoff_base_s,
        max_s=settings.backoff_max_s,
        max_retry_after_s=settings.max_retry_after_s,
    )
    gateway = Gateway(settings, routing, providers, breakers, retry, cache, limiter, budgets, recorder)
    return Container(
        settings=settings,
        routing=routing,
        providers=providers,
        breakers=breakers,
        keys=KeyStore.from_file(settings.key_pepper, settings.api_keys_file),
        cache=cache,
        limiter=limiter,
        budgets=budgets,
        recorder=recorder,
        gateway=gateway,
        redis=redis,
    )
