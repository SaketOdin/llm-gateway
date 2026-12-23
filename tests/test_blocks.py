"""Tool use, documents, images and model settings: forwarded through the pipeline,
streamed as block events, and cached safely."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.cache import CacheDirectives
from app.container import Container
from app.domain import MessagesRequest
from tests.conftest import ADMIN_KEY, ScriptedProvider, body, ctx, fake
from tests.test_gateway import collect, parse_sse

A = {"x-api-key": ADMIN_KEY}
NO_CACHE = CacheDirectives(read=False, write=False)
TOOLS = [{"name": "get_order_status", "description": "Look up an order",
          "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}}]
PDF = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0x"}}
IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}


def req(**kwargs: Any) -> MessagesRequest:
    return MessagesRequest.model_validate(body(**kwargs))


@pytest.fixture
def fake_client(client_factory: Callable[..., TestClient]) -> TestClient:
    return client_factory(providers={"f1": fake("f1"), "f2": fake("f2")})


def test_tool_call_round_trip(fake_client: TestClient) -> None:
    first = fake_client.post("/v1/messages", headers=A, json=body(
        text="Please use get_order_status for order 42", tools=TOOLS))
    assert first.status_code == 200, first.text
    msg = first.json()
    assert msg["stop_reason"] == "tool_use"
    call = msg["content"][0]
    assert call["type"] == "tool_use" and call["name"] == "get_order_status"
    follow_up = body(tools=TOOLS)
    follow_up["messages"] = [
        {"role": "user", "content": "Please use get_order_status for order 42"},
        {"role": "assistant", "content": msg["content"]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call["id"], "content": "shipped"}]},
    ]
    second = fake_client.post("/v1/messages", headers=A, json=follow_up)
    assert second.status_code == 200, second.text
    assert second.json()["stop_reason"] == "end_turn" and second.json()["content"][0]["type"] == "text"


def test_tool_use_answers_are_not_cached(fake_client: TestClient) -> None:
    b = body(text="use get_order_status please", tools=TOOLS)
    fake_client.post("/v1/messages", headers=A, json=b)
    again = fake_client.post("/v1/messages", headers=A, json=b)
    assert again.headers["x-gateway-cache"] == "miss"  # tool ids must not be replayed


def test_stream_relays_tool_use_blocks(fake_client: TestClient) -> None:
    with fake_client.stream("POST", "/v1/messages", headers=A,
                            json=body(text="use get_order_status", tools=TOOLS, stream=True)) as r:
        raw = "".join(r.iter_text())
    events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: ")]
    start = next(e for e in events if e["type"] == "content_block_start")
    assert start["content_block"]["type"] == "tool_use"
    partial = "".join(e["delta"]["partial_json"] for e in events
                      if e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta")
    assert json.loads(partial)["query"] == "use get_order_status"
    assert next(e for e in events if e["type"] == "message_delta")["delta"]["stop_reason"] == "tool_use"


async def test_documents_images_and_settings_reach_the_provider(
    container_factory: Callable[..., Container], scripted: tuple[ScriptedProvider, ScriptedProvider]
) -> None:
    p1, p2 = scripted
    gateway = container_factory(providers={"p1": p1, "p2": p2}).gateway
    r = req(thinking={"type": "adaptive"}, temperature=0.3, output_config={"format": {"type": "json_schema"}},
            effort="low", system=[{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}])
    r.messages[0].content = MessagesRequest.model_validate(body(text="x")).messages[0].content
    r = MessagesRequest.model_validate({**r.model_dump(exclude_none=True), "messages": [
        {"role": "user", "content": [PDF, IMAGE, {"type": "text", "text": "Summarise these"}]}]})
    await gateway.complete(ctx(directives=NO_CACHE), r)
    sent = p1.calls[0]
    assert sent.messages[0]["content"][0] == PDF and sent.messages[0]["content"][1] == IMAGE
    assert sent.system == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
    assert sent.settings["thinking"] == {"type": "adaptive"} and sent.settings["temperature"] == 0.3
    assert sent.settings["output_config"] == {"format": {"type": "json_schema"}, "effort": "low"}


def test_text_only_requests_keep_their_cache_key() -> None:
    # Same canonical form as before tools existed, so existing cache entries stay valid.
    plain = req()
    assert "settings" not in json.dumps(plain.fingerprint())
    assert plain.fingerprint() == req(effort=None).fingerprint()
    assert req(tools=TOOLS).fingerprint() != plain.fingerprint()
    assert req(temperature=0.1).fingerprint() != plain.fingerprint()
    assert req(output_config={"effort": "low"}).fingerprint() == req(effort="low").fingerprint()


def test_estimate_counts_images_and_tools() -> None:
    plain = req(text="hi")
    with_image = MessagesRequest.model_validate({**body(), "messages": [
        {"role": "user", "content": [IMAGE, {"type": "text", "text": "hi"}]}]})
    assert with_image.estimated_input_tokens() >= plain.estimated_input_tokens() + 1600
    assert req(text="hi", tools=TOOLS).estimated_input_tokens() > plain.estimated_input_tokens()


def test_semantic_cache_skips_non_text_requests(container_factory: Callable[..., Container]) -> None:
    cache = container_factory().cache
    assert cache.semantic_scope("acme", req(tools=TOOLS)) is None
    assert cache.semantic_scope("acme", req()) is not None


async def test_cached_blocks_replay_in_streams(
    container_factory: Callable[..., Container], scripted: tuple[ScriptedProvider, ScriptedProvider]
) -> None:
    p1, p2 = scripted
    gateway = container_factory(providers={"p1": p1, "p2": p2}).gateway
    from app.cache import CachedCompletion
    r = req(stream=True)
    await gateway.cache.store("acme", r, CachedCompletion(
        text="answer", model="claude-opus-5-5", provider="p1", stop_reason="end_turn", input_tokens=1,
        output_tokens=1, content=[{"type": "thinking", "thinking": "", "signature": "sig"},
                                  {"type": "text", "text": "answer"}]))
    events = parse_sse(await collect(await gateway.stream(ctx(), r)))
    starts = [e[1]["content_block"]["type"] for e in events if e[0] == "content_block_start"]
    assert starts == ["thinking", "text"]
    assert "".join(e[1]["delta"]["text"] for e in events if e[0] == "content_block_delta") == "answer"
