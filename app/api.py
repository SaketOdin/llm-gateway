"""HTTP API (FastAPI), versioned under /v1."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Header, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.cache import CacheDirectives
from app.container import Container
from app.domain import InvalidRequest, MessagesRequest, MessagesResponse, PermissionDenied, Tenant
from app.gateway import RequestContext
from app.providers.fake import FakeProvider

router = APIRouter(prefix="/v1")


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


ContainerDep = Annotated[Container, Depends(get_container)]


async def get_tenant(
    container: ContainerDep,
    x_api_key: Annotated[str | None, Header()] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> Tenant:
    """Authenticate via ``x-api-key`` (Anthropic style) or ``Authorization: Bearer``."""
    raw = x_api_key
    if raw is None and authorization and authorization.lower().startswith("bearer "):
        raw = authorization[7:].strip()
    return container.keys.authenticate(raw)


TenantDep = Annotated[Tenant, Depends(get_tenant)]


def require_admin(tenant: TenantDep) -> Tenant:
    if tenant.role != "admin":
        raise PermissionDenied("admin role required")
    return tenant


AdminDep = Annotated[Tenant, Depends(require_admin)]


@router.post(
    "/messages",
    response_model=MessagesResponse,
    summary="Create a message (Anthropic Messages-compatible); SSE when stream=true",
)
async def create_message(
    request: Request,
    container: ContainerDep,
    tenant: TenantDep,
    body: Annotated[MessagesRequest, Body()],
    cache_control: Annotated[str | None, Header()] = None,
) -> Any:
    ctx = RequestContext(
        tenant=tenant,
        request_id=request.state.request_id,
        directives=CacheDirectives.from_header(cache_control),
    )
    if body.stream:
        iterator = await container.gateway.stream(ctx, body)
        return StreamingResponse(
            iterator,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    resp = await container.gateway.complete(ctx, body)
    return JSONResponse(
        resp.model_dump(),
        headers={
            "x-gateway-cache": resp.gateway.cache,
            "x-gateway-provider": resp.gateway.provider,
            "x-gateway-provider-latency-ms": f"{resp.gateway.provider_latency_ms:.3f}",
        },
    )


def _parse_ts(value: str | None, default: datetime) -> datetime:
    if value is None:
        return default
    try:
        ts = datetime.fromisoformat(value)
    except ValueError as exc:
        raise InvalidRequest(f"invalid ISO-8601 timestamp: {value!r}") from exc
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


@router.get("/usage", summary="Aggregated usage and cost for a tenant over a time range")
async def get_usage(
    container: ContainerDep,
    caller: TenantDep,
    tenant: Annotated[str | None, Query(description="Default: caller's tenant (admin for others)")] = None,
    from_: Annotated[str | None, Query(alias="from", description="ISO-8601, default: start of month")] = None,
    to: Annotated[str | None, Query(description="ISO-8601, default: now")] = None,
) -> dict[str, Any]:
    target = tenant or caller.tenant_id
    if target != caller.tenant_id and caller.role != "admin":
        raise PermissionDenied("only admins can read another tenant's usage")
    now = datetime.now(UTC)
    start = _parse_ts(from_, now.replace(day=1, hour=0, minute=0, second=0, microsecond=0))
    end = _parse_ts(to, now)
    if end <= start:
        raise InvalidRequest("'to' must be after 'from'")
    await container.recorder.flush()  # read-your-writes on this replica
    report = await container.recorder.store.aggregate(target, start, end)
    tokens_today, usd_month = await container.budgets.current(target)
    return {
        **report.to_dict(),
        "budget": {"tokens_used_today": tokens_today, "usd_used_this_month": round(usd_month, 6)},
    }


@router.get("/models", summary="Model aliases and their provider chains")
async def list_models(container: ContainerDep, _: TenantDep) -> dict[str, Any]:
    return {
        "data": [
            {"alias": alias, "targets": [{"provider": t.provider, "model": t.model} for t in targets]}
            for alias, targets in sorted(container.routing.aliases.items())
        ]
    }


@router.get("/admin/providers", summary="Provider health / circuit-breaker state")
async def provider_health(container: ContainerDep, _: AdminDep) -> dict[str, Any]:
    return {name: {"circuit": b.state.name.lower()} for name, b in container.breakers.items()}


@router.post("/admin/fake-providers/{name}", summary="Inject faults into a fake provider (non-prod)")
async def set_fake_faults(
    name: str, container: ContainerDep, _: AdminDep, changes: Annotated[dict[str, float | bool], Body()]
) -> dict[str, Any]:
    if not container.settings.faults_allowed:
        raise PermissionDenied("fault injection is disabled")
    provider = container.providers.get(name)
    if not isinstance(provider, FakeProvider):
        raise InvalidRequest(f"'{name}' is not a fake provider")
    try:
        faults = provider.set_faults(**changes)
    except ValueError as exc:
        raise InvalidRequest(str(exc)) from exc
    return {"provider": name, "faults": faults.__dict__}


def error_body(error_type: str, message: str, request_id: str | None) -> dict[str, Any]:
    return {"type": "error", "error": {"type": error_type, "message": message}, "request_id": request_id}


def gateway_error_response(status: int, error_type: str, message: str, request: Request,
                           headers: dict[str, str] | None = None) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    return JSONResponse(error_body(error_type, message, request_id), status_code=status, headers=headers)
