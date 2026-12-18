"""Routing table: model alias -> ordered list of (provider, concrete model id).

Callers ask for *capabilities* ("smart", "balanced", "fast"), not vendor model ids.
That lets the platform team upgrade models, shift traffic between the Anthropic API,
Bedrock and Vertex, or add a fallback without any client redeploying.

The table is data (JSON), not code: ``GW_ROUTES_FILE`` points at a file such as
``config/routes.example.json``. Without one, a default table is built from
``GW_PROVIDER_MODE``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import Settings
from app.domain import InvalidRequest

OPUS = "claude-opus-5-5"
SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"
DEFAULT_ALIASES = {"smart": OPUS, "balanced": SONNET, "fast": HAIKU}


@dataclass(frozen=True)
class RouteTarget:
    provider: str
    model: str


@dataclass
class RoutingTable:
    providers: dict[str, dict[str, Any]]
    aliases: dict[str, list[RouteTarget]] = field(default_factory=dict)

    def resolve(self, alias: str) -> list[RouteTarget]:
        targets = self.aliases.get(alias)
        if not targets:
            known = ", ".join(sorted(self.aliases))
            raise InvalidRequest(f"unknown model alias '{alias}'. Known aliases: {known}")
        return targets

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RoutingTable:
        providers = raw["providers"]
        aliases: dict[str, list[RouteTarget]] = {}
        for alias, targets in raw["aliases"].items():
            aliases[alias] = [RouteTarget(t["provider"], t["model"]) for t in targets]
            for t in aliases[alias]:
                if t.provider not in providers:
                    raise ValueError(f"alias '{alias}' references unknown provider '{t.provider}'")
        return cls(providers=providers, aliases=aliases)


def bedrock_model_id(model: str) -> str:
    return model if model.startswith("anthropic.") else f"anthropic.{model}"


def canonical_model(model: str) -> str:
    """Strip platform prefixes so pricing and metrics use one id per model."""
    for prefix in ("global.anthropic.", "us.anthropic.", "eu.anthropic.", "anthropic."):
        if model.startswith(prefix):
            return model[len(prefix) :]
    return model


def default_table(settings: Settings) -> RoutingTable:
    providers: dict[str, dict[str, Any]] = {}
    aliases: dict[str, list[RouteTarget]] = {}

    if settings.provider_mode == "fake":
        base = {
            "type": "fake",
            "latency_ms": settings.fake_latency_ms,
            "jitter_ms": settings.fake_jitter_ms,
            "error_rate": settings.fake_error_rate,
            "rate_limit_rate": settings.fake_rate_limit_rate,
            "stream_chunk_ms": settings.fake_stream_chunk_ms,
        }
        providers = {"fake-primary": dict(base), "fake-secondary": dict(base)}
        for alias, model in DEFAULT_ALIASES.items():
            aliases[alias] = [RouteTarget("fake-primary", model), RouteTarget("fake-secondary", model)]
    else:
        providers["anthropic"] = {"type": "anthropic"}
        if settings.bedrock_enabled:
            providers["bedrock"] = {"type": "bedrock", "region": settings.bedrock_region}
        if settings.vertex_enabled:
            providers["vertex"] = {
                "type": "vertex",
                "project_id": settings.vertex_project_id,
                "region": settings.vertex_region,
            }
        for alias, model in DEFAULT_ALIASES.items():
            chain = [RouteTarget("anthropic", model)]
            if "bedrock" in providers:
                chain.append(RouteTarget("bedrock", bedrock_model_id(model)))
            if "vertex" in providers:
                chain.append(RouteTarget("vertex", model))  # Vertex uses the bare model id
            aliases[alias] = chain

    # Concrete model ids are also routable, so `model="claude-opus-5-5"` works too.
    for alias, model in DEFAULT_ALIASES.items():
        aliases.setdefault(model, aliases[alias])
    return RoutingTable(providers=providers, aliases=aliases)


def load_routing_table(settings: Settings) -> RoutingTable:
    if settings.routes_file:
        return RoutingTable.from_dict(json.loads(Path(settings.routes_file).read_text()))
    return default_table(settings)
