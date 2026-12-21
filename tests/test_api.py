"""HTTP surface: auth, validation, usage aggregation, ops endpoints, security."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.auth import KeyStore, hash_key
from app.domain import AuthError, Tenant
from app.security import redact
from tests.conftest import ADMIN_KEY, MEMBER_KEY, body, fake

A = {"x-api-key": ADMIN_KEY}
B = {"x-api-key": MEMBER_KEY}

# ------------------------------------------------------------------ auth


def test_missing_and_invalid_keys_are_401(client: TestClient) -> None:
    assert client.post("/v1/messages", json=body()).status_code == 401
    resp = client.post("/v1/messages", headers={"x-api-key": "nope"}, json=body())
    assert resp.status_code == 401 and resp.json()["error"]["type"] == "authentication_error"


def test_bearer_token_is_accepted(client: TestClient) -> None:
    resp = client.post("/v1/messages", headers={"Authorization": f"Bearer {ADMIN_KEY}"}, json=body())
    assert resp.status_code == 200


def test_keys_are_stored_only_as_peppered_hmac() -> None:
    store = KeyStore("pepper", [])
    store.add("gw_secret", Tenant("t", "team"))
    assert "gw_secret" not in store._by_hash
    assert hash_key("gw_secret", "pepper") in store._by_hash
    assert hash_key("gw_secret", "other-pepper") != hash_key("gw_secret", "pepper")
    assert store.authenticate("gw_secret").tenant_id == "t"
    with pytest.raises(AuthError):
        store.authenticate("gw_wrong")


def test_dev_key_file_contains_no_raw_keys() -> None:
    raw = Path("config/api_keys.dev.json").read_text()
    assert "dev-key" not in raw
    assert all(len(r["key_hash"]) == 64 for r in json.loads(raw))


# ------------------------------------------------------------------ validation


@pytest.mark.parametrize(
    "extra",
    [
        {"temperature": 0.2},
        {"top_p": 0.9},
        {"top_k": 5},
        {"thinking": {"type": "adaptive", "display": "summarized"}},
        {"output_config": {"effort": "low"}},
    ],
)
def test_model_settings_are_forwarded_not_rejected(client: TestClient, extra: dict) -> None:
    # Whether a model accepts a setting is the model's call: the gateway forwards it.
    resp = client.post("/v1/messages", headers=A, json=body(**extra))
    assert resp.status_code == 200, resp.text


def test_unknown_top_level_fields_are_still_rejected(client: TestClient) -> None:
    resp = client.post("/v1/messages", headers=A, json=body(not_a_field=1))
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request_error"


def test_unknown_block_types_are_rejected(client: TestClient) -> None:
    b = body()
    b["messages"][0]["content"] = [{"type": "hologram", "data": "x"}]
    assert client.post("/v1/messages", headers=A, json=b).status_code == 400


def test_assistant_prefill_is_rejected(client: TestClient) -> None:
    b = body()
    b["messages"].append({"role": "assistant", "content": "Sure, here"})
    resp = client.post("/v1/messages", headers=A, json=b)
    assert resp.status_code == 400 and "prefill" in resp.json()["error"]["message"]


def test_oversized_body_is_413(client_factory: Callable[..., TestClient]) -> None:
    from tests.conftest import make_settings

    client = client_factory(settings=make_settings(max_request_bytes=500))
    resp = client.post("/v1/messages", headers=A, json=body(text="x" * 1000))
    assert resp.status_code == 413


def test_request_id_is_echoed(client: TestClient) -> None:
    resp = client.get("/healthz", headers={"x-request-id": "abc-123"})
    assert resp.headers["x-request-id"] == "abc-123"


# ------------------------------------------------------------------ usage


def test_usage_endpoint_aggregates_by_model(client: TestClient) -> None:
    h = {**A, "Cache-Control": "no-store"}
    client.post("/v1/messages", headers=h, json=body(model="smart", text="one"))
    client.post("/v1/messages", headers=h, json=body(model="smart", text="two"))
    client.post("/v1/messages", headers=h, json=body(model="fast", text="three"))
    client.post("/v1/messages", headers=A, json=body(model="fast", text="four"))
    client.post("/v1/messages", headers=A, json=body(model="fast", text="four"))  # exact cache hit
    usage = client.get("/v1/usage", headers=A).json()
    assert usage["tenant"] == "acme"
    assert usage["totals"]["requests"] == 5
    assert usage["totals"]["cache_hits"] == 1
    models = {m["model"]: m for m in usage["by_model"]}
    assert models["claude-opus-5-5"]["requests"] == 2
    assert models["claude-haiku-5-5"]["requests"] == 3
    assert usage["totals"]["cost_usd"] == pytest.approx(sum(m["cost_usd"] for m in usage["by_model"]))
    assert models["claude-opus-5-5"]["cost_usd"] > models["claude-haiku-5-5"]["cost_usd"]


def test_usage_time_range_filter(client: TestClient) -> None:
    client.post("/v1/messages", headers=A, json=body())
    future = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    later = (datetime.now(UTC) + timedelta(days=2)).isoformat()
    resp = client.get("/v1/usage", headers=A, params={"from": future, "to": later})
    assert resp.json()["totals"]["requests"] == 0
    bad = client.get("/v1/usage", headers=A, params={"from": later, "to": future})
    assert bad.status_code == 400


def test_usage_is_tenant_scoped_and_admin_can_read_others(client: TestClient) -> None:
    client.post("/v1/messages", headers=B, json=body())
    assert client.get("/v1/usage", headers=A).json()["totals"]["requests"] == 0
    assert client.get("/v1/usage", headers=B).json()["totals"]["requests"] == 1
    assert client.get("/v1/usage", headers=B, params={"tenant": "acme"}).status_code == 403
    assert client.get("/v1/usage", headers=A, params={"tenant": "globex"}).json()["totals"]["requests"] == 1


# ------------------------------------------------------------------ ops


def test_health_ready_and_metrics(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json()["ready"] is True
    client.post("/v1/messages", headers=A, json=body())
    metrics = client.get("/metrics").text
    for name in ("gateway_requests_total", "gateway_request_seconds", "gateway_provider_seconds",
                 "gateway_cache_lookups_total", "gateway_circuit_state", "gateway_cost_usd_total",
                 "gateway_overhead_seconds"):
        assert name in metrics


def test_models_endpoint_lists_aliases(client: TestClient) -> None:
    aliases = {m["alias"] for m in client.get("/v1/models", headers=A).json()["data"]}
    assert {"smart", "balanced", "fast"} <= aliases


def test_fault_injection_opens_breaker_and_fails_over_over_http(
    client_factory: Callable[..., TestClient],
) -> None:
    client = client_factory(providers={"fake-primary": fake("fake-primary"),
                                       "fake-secondary": fake("fake-secondary")})
    h = {**A, "Cache-Control": "no-store"}
    url = "/v1/admin/fake-providers/fake-primary"
    assert client.post(url, headers=B, json={"error_rate": 1}).status_code == 403  # members can't
    assert client.post(url, headers=A, json={"error_rate": 1.0}).status_code == 200
    providers = [client.post("/v1/messages", headers=h, json=body()).json()["gateway"]["provider"]
                 for _ in range(6)]
    assert set(providers) == {"fake-secondary"}
    health = client.get("/v1/admin/providers", headers=A).json()
    assert health["fake-primary"]["circuit"] == "open"
    assert health["fake-secondary"]["circuit"] == "closed"


def test_fault_injection_disabled_in_prod_like_config(client_factory: Callable[..., TestClient]) -> None:
    from tests.conftest import make_settings

    client = client_factory(settings=make_settings(fault_injection_enabled=False))
    resp = client.post("/v1/admin/fake-providers/fake-primary", headers=A, json={"error_rate": 1.0})
    assert resp.status_code == 403


# ------------------------------------------------------------------ security


def test_pii_and_secrets_are_redacted() -> None:
    line = ("user jane.doe@example.com card 4111 1111 1111 1111 key sk-ant-api03-abcdefghijkl "
            "gw_abcdefghijklmnopqrstuvwx phone +1 415-555-0100")
    out = redact(line)
    for secret in ("jane.doe@example.com", "4111 1111", "sk-ant-api03", "gw_abcdefghijkl", "555-0100"):
        assert secret not in out
    assert "[REDACTED_EMAIL]" in out


def test_prod_refuses_dev_pepper() -> None:
    from tests.conftest import make_settings

    with pytest.raises(ValueError, match="KEY_PEPPER"):
        make_settings(env="prod").validate_for_prod()
