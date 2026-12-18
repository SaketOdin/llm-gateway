"""Per-model pricing and cost calculation (USD per 1M tokens).

First-party Anthropic API list prices. Bedrock / Vertex bill through the cloud
provider and may differ; this table is the single place to change that. Prices
change - verify against the provider pricing pages before using this for invoicing.

Cache writes are priced at 1.25x input (5-minute TTL); cache reads use the published
cache-read rate.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.domain import Usage
from app.routing import canonical_model


@dataclass(frozen=True)
class ModelPrice:
    input: float
    output: float
    cache_read: float
    cache_write: float


PRICES: dict[str, ModelPrice] = {
    "claude-opus-5-5": ModelPrice(input=4.00, output=20.00, cache_read=0.20, cache_write=5.00),
    "claude-sonnet-5-5": ModelPrice(input=2.00, output=10.00, cache_read=0.10, cache_write=2.50),
    "claude-haiku-5-5": ModelPrice(input=0.10, output=0.50, cache_read=0.01, cache_write=0.125),
}

# Unknown models are billed at the most expensive known rate rather than $0: a
# missing price entry must never make traffic look free.
_FALLBACK = max(PRICES.values(), key=lambda p: p.output)


def price_for(model: str) -> ModelPrice:
    return PRICES.get(canonical_model(model), _FALLBACK)


def cost_usd(model: str, usage: Usage) -> float:
    p = price_for(model)
    total = (
        usage.input_tokens * p.input
        + usage.output_tokens * p.output
        + usage.cache_read_input_tokens * p.cache_read
        + usage.cache_creation_input_tokens * p.cache_write
    ) / 1_000_000
    return round(total, 8)


def estimate_cost_usd(model: str, input_tokens: int, max_output_tokens: int) -> float:
    """Worst-case cost used for the pre-flight budget reservation."""
    return cost_usd(model, Usage(input_tokens=input_tokens, output_tokens=max_output_tokens))
