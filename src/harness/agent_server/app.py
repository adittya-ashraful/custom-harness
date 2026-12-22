"""FastAPI API Server factory for the Distributed Harness AgentServer.

API Server containers handle HTTP requests, durable run enqueueing, read-only
checkpoint inspection, and real-time SSE event streaming. They NEVER execute
agent graphs — separate `QueueWorker` containers claim and execute queued runs.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from langgraph.checkpoint.base import BaseCheckpointSaver

from harness.agent_server.auth import APIKeyAuthenticator, SlidingWindowRateLimiter
from harness.agent_server.metrics import (
    bind_log_context,
    configure_json_logging,
    get_metrics_registry,
    reset_log_context,
)
from harness.agent_server.pubsub.base import PubSubBroker
from harness.agent_server.queue.base import QueueStore
from harness.agent_server.routers.assistants import create_assistants_router
from harness.agent_server.routers.crons import create_crons_router
from harness.agent_server.routers.mcp import create_mcp_router
from harness.agent_server.routers.memories import create_memories_router
from harness.agent_server.routers.runs import create_runs_router
from harness.agent_server.routers.threads import create_threads_router
from harness.agent_server.runtime import AgentServerRuntime
from harness.core.settings import Settings
from harness.mcp.config import MCPServerConfig
from harness.mcp.manager import MCPManager
from harness.mcp.store import MCPConfigStore
from harness.memory.store import MemoryPersistenceManager
from harness.subagents.registry import SubAgentRegistry
from harness.tools.registry import ToolRegistry


def create_app(
    *,
    runtime: AgentServerRuntime | None = None,
    settings: Settings | None = None,
    tool_registry: ToolRegistry | None = None,
    subagent_registry: SubAgentRegistry | None = None,
    persistence: MemoryPersistenceManager | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    queue_store: QueueStore | None = None,
    pubsub_broker: PubSubBroker | None = None,
    mcp_config_store: MCPConfigStore | None = None,
    mcp_manager: MCPManager | None = None,
    initial_mcp_servers: Iterable[MCPServerConfig] | None = None,
    enable_persistence: bool | None = None,
    enable_mcp: bool = True,
    start_health_monitor: bool = True,
    title: str = "Harness AgentServer",
    version: str = "0.1.0",
) -> FastAPI:
    """Create a stateless FastAPI API Server mounting threads, runs/SSE, and MCP routes."""
    server_runtime = runtime or AgentServerRuntime(
        settings=settings,
        tool_registry=tool_registry,
        subagent_registry=subagent_registry,
        persistence=persistence,
        checkpointer=checkpointer,
        queue_store=queue_store,
        pubsub_broker=pubsub_broker,
        mcp_config_store=mcp_config_store,
        mcp_manager=mcp_manager,
        initial_mcp_servers=initial_mcp_servers,
        enable_persistence=enable_persistence,
        enable_mcp=enable_mcp,
        start_health_monitor=start_health_monitor,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.runtime = server_runtime
        # Start runtime FIRST so `persistence.store` is ready before lazily constructing `mcp_manager`
        await server_runtime.startup()
        if server_runtime._enable_mcp:
            app.state.mcp_manager = server_runtime.mcp_manager
        try:
            yield
        finally:
            await server_runtime.shutdown()

    app = FastAPI(title=title, version=version, lifespan=lifespan)
    app.state.runtime = server_runtime
    app.state.authenticator = APIKeyAuthenticator(server_runtime.settings)

    # Optional CORS middleware
    origins = [
        o.strip()
        for o in (server_runtime.settings.cors_allowed_origins or "").split(",")
        if o.strip()
    ]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # Optional per-client sliding-window rate limiter
    rate_limiter = SlidingWindowRateLimiter(server_runtime.settings.rate_limit_rpm)
    if rate_limiter.enabled:
        @app.middleware("http")
        async def _rate_limit_middleware(request: Request, call_next: Any) -> Any:
            if request.url.path in ("/health", "/ready", "/metrics"):
                return await call_next(request)
            client_host = request.client.host if request.client else "unknown"
            key_hdr = request.headers.get("authorization") or request.headers.get("x-api-key") or client_host
            allowed, retry_after = rate_limiter.check(key_hdr)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Try again shortly."},
                    headers={"Retry-After": str(retry_after)},
                )
            return await call_next(request)

    # HTTP request metrics + W3C traceparent log-context middleware
    @app.middleware("http")
    async def _observability_middleware(request: Request, call_next: Any) -> Any:
        traceparent = request.headers.get("traceparent")
        tokens = bind_log_context(traceparent=traceparent)
        try:
            response = await call_next(request)
            get_metrics_registry().inc(
                "harness_http_requests_total",
                method=request.method,
                status=str(response.status_code),
            )
            if traceparent and "traceparent" not in response.headers:
                response.headers["traceparent"] = traceparent
            return response
        finally:
            reset_log_context(tokens)

    app.include_router(create_threads_router())
    app.include_router(create_runs_router())
    app.include_router(create_mcp_router())
    app.include_router(create_memories_router())
    app.include_router(create_assistants_router())
    app.include_router(create_crons_router())

    @app.get("/metrics")
    async def service_metrics() -> PlainTextResponse:
        """Prometheus text exposition endpoint (`0.0.4`)."""
        registry = get_metrics_registry()
        try:
            workers = await server_runtime.queue_store.list_active_workers(
                stale_after_s=server_runtime.settings.worker_stale_heartbeat_s
            )
            registry.set_gauge("harness_active_workers", len(workers))
            registry.set_gauge(
                "harness_active_jobs",
                sum(w.active_jobs for w in workers),
            )
        except Exception:
            pass
        return PlainTextResponse(
            content=registry.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/health")
    async def service_health() -> dict[str, Any]:
        mcp_count = (
            len(server_runtime.mcp_manager.list_servers())
            if server_runtime._enable_mcp and server_runtime.is_started
            else 0
        )
        return {
            "status": "ok",
            "role": "api",
            "started": server_runtime.is_started,
            "mcp_servers": mcp_count,
            "registered_tools": len(server_runtime.tool_registry.names()),
        }

    @app.get("/ready")
    async def service_readiness() -> JSONResponse:
        errors: list[str] = []
        redis_ok = False
        db_ok = True
        workers: list[Any] = []

        try:
            redis_ok = await server_runtime.pubsub_broker.ping()
        except Exception as exc:
            errors.append(f"pubsub: {type(exc).__name__}: {exc}")

        try:
            workers = await server_runtime.queue_store.list_active_workers(
                stale_after_s=server_runtime.settings.worker_stale_heartbeat_s
            )
        except Exception as exc:
            db_ok = False
            errors.append(f"database: {type(exc).__name__}: {exc}")

        ready = server_runtime.is_started and db_ok and redis_ok and len(workers) > 0
        body: dict[str, Any] = {
            "ready": ready,
            "role": "api",
            "db_ok": db_ok,
            "pubsub_ok": redis_ok,
            "active_workers": len(workers),
            "workers": [w.to_dict() for w in workers],
        }
        if errors:
            body["errors"] = errors
        return JSONResponse(status_code=200 if ready else 503, content=body)

    return app


def main() -> None:
    """CLI entry point for running an API Server container (`harness-api`)."""
    settings = Settings()
    if settings.log_json:
        configure_json_logging()
    uvicorn.run(
        "harness.agent_server.app:create_app",
        factory=True,
        host="0.0.0.0",
        port=8000,
    )
