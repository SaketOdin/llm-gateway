"""ASGI entrypoint: ``uvicorn app.main:app``."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api import gateway_error_response, router
from app.config import Settings, get_settings
from app.container import Container, build_container
from app.domain import GatewayError
from app.observability import HTTP_REQUESTS, configure_logging, configure_tracing
from app.security import BodySizeLimitMiddleware

log = structlog.get_logger()


class RequestContextMiddleware:
    """Pure-ASGI middleware (cheaper than BaseHTTPMiddleware and streaming-safe):
    assigns a request id, binds it to every log line, echoes it as X-Request-ID and
    records per-route HTTP metrics."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        incoming = headers.get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if 0 < len(incoming) <= 128 else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        structlog.contextvars.bind_contextvars(request_id=request_id)
        status = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message.setdefault("headers", [])
                message["headers"] = [*message["headers"], (b"x-request-id", request_id.encode())]
            await send(message)

        start = time.perf_counter()
        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            route = scope.get("route")
            path = getattr(route, "path", "unmatched")
            HTTP_REQUESTS.labels(path, scope.get("method", ""), str(status)).inc()
            if path != "/metrics":
                log.info("request", method=scope.get("method"), path=path, status=status,
                         duration_ms=round((time.perf_counter() - start) * 1000, 2))
            structlog.contextvars.clear_contextvars()


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.env)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        c = container or build_container(settings)
        await c.start()
        app.state.container = c
        try:
            yield
        finally:
            await c.close()

    app = FastAPI(
        title="LLM Gateway",
        version="0.1.0",
        description="Unified, reliable, cost-aware gateway in front of Claude "
        "(Anthropic API, Amazon Bedrock, Google Vertex AI).",
        lifespan=lifespan,
    )
    app.include_router(router)

    @app.exception_handler(GatewayError)
    async def handle_gateway_error(request: Request, exc: GatewayError) -> JSONResponse:
        return gateway_error_response(exc.status_code, exc.error_type, exc.message, request, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = "; ".join(
            f"{'.'.join(str(p) for p in e.get('loc', ())[1:]) or 'body'}: {e.get('msg')}"
            for e in exc.errors()
        )
        return gateway_error_response(400, "invalid_request_error", details, request)

    @app.get("/healthz", tags=["ops"])
    async def liveness() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", tags=["ops"])
    async def readiness(request: Request) -> JSONResponse:
        c: Container = request.app.state.container
        checks = {"usage_store": await c.recorder.store.ping()}
        if c.redis is not None:
            try:
                checks["redis"] = bool(await c.redis.ping())
            except Exception:
                checks["redis"] = False
        ok = all(checks.values())
        return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)

    @app.get("/metrics", tags=["ops"])
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    if settings.otel_enabled:
        configure_tracing(app, settings.service_name, settings.otel_endpoint)

    # Outermost first on the wire: size limit -> request context -> app.
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    return app


app = create_app()
