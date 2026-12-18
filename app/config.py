"""Typed configuration loaded from environment variables (12-factor).

Every setting is prefixed ``GW_`` (e.g. ``GW_STATE_BACKEND=redis``). Provider
credentials are deliberately *not* settings here: the Anthropic SDK clients read
them from their standard environment variables / cloud credential chains
(``ANTHROPIC_API_KEY`` or ``ant auth login``, AWS credentials, GCP ADC), which in
production are injected from a secret store.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

DEV_PEPPER = "dev-pepper-change-me"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="GW_", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    service_name: str = "llm-gateway"

    # --- Providers / routing
    # "fake": every alias routes to two deterministic fake providers (offline demo,
    # tests, CI and load tests). "live": Anthropic API first, then Bedrock / Vertex
    # if enabled below. GW_ROUTES_FILE overrides both with an explicit JSON table.
    provider_mode: Literal["fake", "live"] = "fake"
    routes_file: str | None = None
    bedrock_enabled: bool = False
    bedrock_region: str = "us-east-1"
    vertex_enabled: bool = False
    vertex_project_id: str | None = None
    vertex_region: str = "global"
    # Server-side refusal fallback on the first-party API for models that support it.
    anthropic_refusal_fallback: bool = True

    # Fake provider knobs (used when provider_mode=fake)
    fake_latency_ms: float = 50.0
    fake_jitter_ms: float = 10.0
    fake_error_rate: float = 0.0
    fake_rate_limit_rate: float = 0.0
    fake_stream_chunk_ms: float = 2.0
    fake_seed: int = 7
    # Enables POST /v1/admin/fake-providers/{name} for fault injection (never in prod).
    fault_injection_enabled: bool = True

    # --- Reliability
    max_attempts_per_provider: int = 2
    backoff_base_s: float = 0.1
    backoff_max_s: float = 2.0
    max_retry_after_s: float = 5.0  # longer Retry-After => fail over instead of waiting
    provider_timeout_s: float = 60.0  # non-streaming attempt / stream time-to-first-event
    stream_idle_timeout_s: float = 30.0
    breaker_failure_threshold: int = 5
    breaker_cooldown_s: float = 10.0
    breaker_half_open_max_calls: int = 1

    # --- Shared state backends ("memory" = single process; "redis"/"postgres" = prod)
    state_backend: Literal["memory", "redis"] = "memory"
    usage_backend: Literal["memory", "postgres"] = "memory"
    redis_url: str = "redis://localhost:6379/0"
    redis_max_connections: int = 100
    redis_pool_timeout_s: float = 5.0
    database_url: str = "postgresql://gateway:gateway@localhost:5432/gateway"
    usage_flush_interval_s: float = 1.0
    usage_batch_size: int = 200

    # --- Caching
    cache_enabled: bool = True
    cache_ttl_s: int = 3600
    semantic_cache_enabled: bool = True
    semantic_threshold: float = 0.95
    semantic_max_entries_per_scope: int = 1000
    semantic_max_prompt_chars: int = 2000
    embedding_dim: int = 256

    # --- Quotas (defaults; overridable per API key)
    default_rpm: int = 600
    default_daily_token_budget: int = 5_000_000
    default_monthly_usd_budget: float = 500.0

    # --- Security
    # HMAC pepper for API-key hashing. MUST come from a secret store in prod.
    key_pepper: str = DEV_PEPPER
    api_keys_file: str = "config/api_keys.dev.json"
    max_request_bytes: int = 1_000_000
    log_prompts: bool = False  # never log prompt/response bodies unless explicitly enabled

    otel_enabled: bool = False
    otel_endpoint: str = "http://localhost:4317"

    def validate_for_prod(self) -> None:
        if self.env != "prod":
            return
        if self.key_pepper == DEV_PEPPER:
            raise ValueError("GW_KEY_PEPPER must be set to a secret value in prod")

    @property
    def faults_allowed(self) -> bool:
        """Fault injection is hard-disabled in prod regardless of the flag."""
        return self.fault_injection_enabled and self.env != "prod"


@lru_cache
def get_settings() -> Settings:
    return Settings()
