"""Exact + semantic response cache, header bypass and tenant isolation (via HTTP)."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from app.cache import CacheDirectives, MemoryKVCache, MemorySemanticIndex, ResponseCache
from app.domain import MessagesRequest
from app.embeddings import HashingEmbedder, cosine
from tests.conftest import ADMIN_KEY, MEMBER_KEY, ScriptedProvider, body

A = {"x-api-key": ADMIN_KEY}
B = {"x-api-key": MEMBER_KEY}


@pytest.fixture
def setup(client_factory: Callable[..., TestClient]) -> tuple[TestClient, ScriptedProvider]:
    p1, p2 = ScriptedProvider("p1"), ScriptedProvider("p2")
    return client_factory(providers={"p1": p1, "p2": p2}), p1


def post(client: TestClient, headers: dict[str, str], **kwargs: object) -> dict:
    resp = client.post("/v1/messages", headers=headers, json=body(**kwargs))  # type: ignore[arg-type]
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_exact_cache_hit_skips_provider_and_costs_nothing(setup) -> None:
    client, p1 = setup
    first = post(client, A)
    second = post(client, A)
    assert first["gateway"]["cache"] == "miss" and first["gateway"]["cost_usd"] > 0
    assert second["gateway"]["cache"] == "exact" and second["gateway"]["cost_usd"] == 0
    assert second["content"] == first["content"]
    assert len(p1.calls) == 1


def test_string_and_block_content_share_an_exact_cache_entry(setup) -> None:
    client, p1 = setup
    post(client, A, text="hello")
    blocks = body()
    blocks["messages"] = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    resp = client.post("/v1/messages", headers=A, json=blocks).json()
    assert resp["gateway"]["cache"] == "exact" and len(p1.calls) == 1


def test_semantic_hit_for_near_duplicate_prompt(setup) -> None:
    client, p1 = setup
    post(client, A, text="How do I reset my VPN password?")
    resp = post(client, A, text="how do i reset my vpn password")
    assert resp["gateway"]["cache"] == "semantic"
    assert len(p1.calls) == 1


LANDLORD = ("Write a short and polite email to my landlord explaining that the kitchen tap has been leaking "
            "since last week and asking whether the plumber can come to the flat on {} morning before work")


@pytest.mark.parametrize(("first", "second"), [
    (LANDLORD.format("Monday"), LANDLORD.format("Friday")),
    (LANDLORD.format("Monday") + " as it is safe", LANDLORD.format("Monday") + " as it is not safe"),
    (LANDLORD.format("Monday") + " at 7%", LANDLORD.format("Monday") + " at 19%"),
])
def test_one_changed_word_is_never_a_semantic_hit(setup, first: str, second: str) -> None:
    client, p1 = setup
    post(client, A, text=first)
    assert post(client, A, text=second)["gateway"]["cache"] == "miss"
    assert len(p1.calls) == 2
    assert post(client, A, text=first.lower() + ".")["gateway"]["cache"] == "semantic"


def test_semantic_miss_below_threshold(setup) -> None:
    client, p1 = setup
    post(client, A, text="How do I reset my VPN password?")
    resp = post(client, A, text="How do I reset my laptop BIOS settings to factory defaults?")
    assert resp["gateway"]["cache"] == "miss"
    assert len(p1.calls) == 2


def test_semantic_scope_includes_system_prompt_and_max_tokens(setup) -> None:
    client, p1 = setup
    post(client, A, text="Summarise our refund policy")
    assert post(client, A, text="Summarise our refund policy", system="Answer in French")["gateway"][
        "cache"] == "miss"
    assert post(client, A, text="Summarise our refund policy", max_tokens=999)["gateway"]["cache"] == "miss"


def test_no_cache_header_bypasses_lookup_but_refreshes_entry(setup) -> None:
    client, p1 = setup
    post(client, A)
    resp = client.post("/v1/messages", headers={**A, "Cache-Control": "no-cache"}, json=body()).json()
    assert resp["gateway"]["cache"] == "bypass"
    assert len(p1.calls) == 2


def test_no_store_header_neither_reads_nor_writes(setup) -> None:
    client, p1 = setup
    client.post("/v1/messages", headers={**A, "Cache-Control": "no-store"}, json=body())
    assert post(client, A)["gateway"]["cache"] == "miss"
    assert len(p1.calls) == 2


def test_cache_is_isolated_per_tenant(setup) -> None:
    client, p1 = setup
    post(client, A, text="What is our Q3 revenue?")
    other = post(client, B, text="What is our Q3 revenue?")
    assert other["gateway"]["cache"] == "miss"
    assert len(p1.calls) == 2


def test_streaming_request_is_served_from_cache_as_sse(setup) -> None:
    client, p1 = setup
    post(client, A)
    resp = client.post("/v1/messages", headers=A, json=body(stream=True))
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert '"cache":"exact"' in resp.text and len(p1.calls) == 1


# --------------------------------------------------------------- unit level


async def test_multi_turn_requests_are_not_semantically_cached() -> None:
    cache = ResponseCache(MemoryKVCache(), MemorySemanticIndex(), HashingEmbedder(64))
    multi = MessagesRequest.model_validate({
        "model": "smart", "max_tokens": 10,
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
                     {"role": "user", "content": "and?"}],
    })
    assert cache.semantic_scope("t", multi) is None


def test_cache_directives_parse_header() -> None:
    assert CacheDirectives.from_header(None) == CacheDirectives(True, True)
    assert CacheDirectives.from_header("no-cache") == CacheDirectives(False, True)
    assert CacheDirectives.from_header("no-store, max-age=0") == CacheDirectives(False, False)


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    e = HashingEmbedder(128)
    v1, v2 = e.embed("Reset my password"), e.embed("Reset my password")
    assert v1 == v2
    assert cosine(v1, v1) == pytest.approx(1.0)
    assert cosine(v1, e.embed("quarterly revenue forecast")) < 0.5


def test_fake_and_live_answers_never_share_cache_entries() -> None:
    from app.cache import MemoryKVCache, MemorySemanticIndex, ResponseCache
    from app.domain import MessagesRequest
    from app.embeddings import HashingEmbedder

    kv, sem = MemoryKVCache(), MemorySemanticIndex()
    fake_cache = ResponseCache(kv, sem, HashingEmbedder(), namespace="fake")
    live_cache = ResponseCache(kv, sem, HashingEmbedder(), namespace="live")
    req = MessagesRequest.model_validate(
        {"model": "fast", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]})
    assert fake_cache.exact_key("acme", req) != live_cache.exact_key("acme", req)
    assert fake_cache.semantic_scope("acme", req) != live_cache.semantic_scope("acme", req)
