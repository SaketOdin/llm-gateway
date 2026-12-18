from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.container import Container, build_container
from app.domain import Tenant, Usage
from app.gateway import RequestContext
from app.main import create_app
from app.providers.base import (
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    StreamEnd,
    StreamEvent,
    TextDelta,
)
from app.providers.fake import FakeFaults, FakeProvider
from app.routing import RouteTarget, RoutingTable

ADMIN_KEY = "key-admin-acme"
MEMBER_KEY = "key-member-globex"


def make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "env": "test",
        "api_keys_file": "does-not-exist.json",
        "fake_latency_ms": 1.0,
        "fake_jitter_ms": 0.0,
        "fake_stream_chunk_ms": 0.0,
        "backoff_base_s": 0.0,
        "backoff_max_s": 0.0,
        "usage_flush_interval_s": 60.0,
    }
    base.update(overrides)
    return Settings(**base)


class ScriptedProvider:
    """Provider whose outcomes are scripted per call: ProviderError instances are
    raised, anything else returns a successful response."""

    def __init__(self, name: str, outcomes: list[Any] | None = None, text: str = "hello world") -> None:
        self.name = name
        self.outcomes = list(outcomes or [])
        self.text = text
        self.calls: list[ProviderRequest] = []

    def _next(self) -> Any:
        return self.outcomes.pop(0) if self.outcomes else "ok"

    async def complete(self, req: ProviderRequest) -> ProviderResponse:
        self.calls.append(req)
        outcome = self._next()
        if isinstance(outcome, Exception):
            raise outcome
        return ProviderResponse(
            id=f"msg_{self.name}", model=req.model, text=self.text, stop_reason="end_turn",
            usage=Usage(input_tokens=100, output_tokens=50),
        )

    async def stream(self, req: ProviderRequest) -> AsyncIterator[StreamEvent]:
        self.calls.append(req)
        outcome = self._next()
        if isinstance(outcome, Exception):
            raise outcome
        for i, word in enumerate(self.text.split()):
            yield TextDelta(word if i == 0 else " " + word)
            if outcome == "fail_mid_stream":
                raise ProviderError("reset", retryable=True)
        yield StreamEnd(id=f"msg_{self.name}", model=req.model, stop_reason="end_turn",
                        usage=Usage(input_tokens=100, output_tokens=50))

    async def close(self) -> None:
        return None


def two_provider_routing(primary: str = "p1", secondary: str = "p2") -> RoutingTable:
    return RoutingTable(
        providers={primary: {"type": "test"}, secondary: {"type": "test"}},
        aliases={
            "smart": [RouteTarget(primary, "claude-opus-5-5"), RouteTarget(secondary, "claude-opus-5-5")],
            "fast": [RouteTarget(primary, "claude-haiku-5-5"), RouteTarget(secondary, "claude-haiku-5-5")],
        },
    )


def register_keys(container: Container) -> None:
    container.keys.add(ADMIN_KEY, Tenant("acme", "search", role="admin"))
    container.keys.add(MEMBER_KEY, Tenant("globex", "support", role="member"))


@pytest.fixture
def scripted() -> tuple[ScriptedProvider, ScriptedProvider]:
    return ScriptedProvider("p1"), ScriptedProvider("p2")


@pytest.fixture
def container_factory() -> Callable[..., Container]:
    def factory(
        settings: Settings | None = None,
        providers: dict[str, Any] | None = None,
        routing: RoutingTable | None = None,
    ) -> Container:
        settings = settings or make_settings()
        if providers is not None and routing is None:
            routing = two_provider_routing(*providers.keys())
        c = build_container(settings, providers=providers, routing=routing)
        c.gateway._sleep = _no_sleep  # tests never wait on backoff
        register_keys(c)
        return c

    return factory


async def _no_sleep(_: float) -> None:
    return None


@pytest.fixture
def client_factory(container_factory: Callable[..., Container]) -> Iterator[Callable[..., TestClient]]:
    clients: list[TestClient] = []

    def factory(**kwargs: Any) -> TestClient:
        container = container_factory(**kwargs)
        client = TestClient(create_app(container.settings, container=container))
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(client_factory: Callable[..., TestClient]) -> TestClient:
    return client_factory()


def ctx(tenant: str = "acme", **kwargs: Any) -> RequestContext:
    return RequestContext(tenant=Tenant(tenant, "team"), request_id="req-test", **kwargs)


def body(model: str = "smart", text: str = "What is a circuit breaker?", **kwargs: Any) -> dict[str, Any]:
    return {"model": model, "max_tokens": 256, "messages": [{"role": "user", "content": text}], **kwargs}


def fake(name: str, **faults: Any) -> FakeProvider:
    return FakeProvider(name, FakeFaults(latency_ms=0, jitter_ms=0, stream_chunk_ms=0, **faults))
