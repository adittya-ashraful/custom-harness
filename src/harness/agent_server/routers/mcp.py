"""Dedicated FastAPI router for runtime MCP 2.0 server, tool, health, and policy management."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from harness.agent_server.auth import require_admin
from harness.agent_server.schemas import (
    MCPAgentPolicyRequest,
    MCPRefreshRequest,
    MCPServerCreateRequest,
    MCPServerStatusResponse,
    MCPToolSummary,
)
from harness.core.settings import ConfigurationError, Settings
from harness.mcp.auth import validate_env_template_allowlist, validate_mcp_url_ssrf
from harness.mcp.config import MCPServerConfig
from harness.mcp.manager import MCPManager


def _default_get_mcp_manager(request: Request) -> MCPManager:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is not None and hasattr(runtime, "mcp_manager"):
        return runtime.mcp_manager
    manager = getattr(request.app.state, "mcp_manager", None)
    if isinstance(manager, MCPManager):
        return manager
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="MCPManager is not initialized on AgentServer app.state.",
    )


def _get_optional_runtime(request: Request) -> Any | None:
    return getattr(request.app.state, "runtime", None)


def _validate_http_mcp_security(config: MCPServerConfig, settings: Settings) -> None:
    """Enforce HTTP API MCP security boundaries: block stdio RCE, SSRF, and env secret exfiltration."""
    if config.transport == "stdio" and not settings.mcp_allow_http_stdio:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Registering 'stdio' MCP servers via HTTP API is disabled for security "
                "(set MCP_ALLOW_HTTP_STDIO=true to allow)."
            ),
        )

    if config.transport in ("streamable_http", "sse") and config.url:
        try:
            validate_mcp_url_ssrf(config.url, allow_private=settings.mcp_allow_private_urls)
        except PermissionError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    allowed_prefixes = [
        p.strip() for p in (settings.mcp_allowed_env_prefixes or "").split(",") if p.strip()
    ]
    try:
        validate_env_template_allowlist(config.headers, allowed_prefixes=allowed_prefixes)
        validate_env_template_allowlist(config.env, allowed_prefixes=allowed_prefixes)
        validate_env_template_allowlist(config.auth.headers, allowed_prefixes=allowed_prefixes)
        for env_field in (
            config.auth.token_env,
            config.auth.client_id_env,
            config.auth.client_secret_env,
        ):
            if env_field and (
                not allowed_prefixes
                or not any(env_field.startswith(pref) for pref in allowed_prefixes)
            ):
                raise PermissionError(
                    f"Auth env var {env_field!r} is not in allowed prefixes {allowed_prefixes}."
                )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc


async def _persist_and_broadcast_server(
    request: Request,
    *,
    action: str,
    config: MCPServerConfig | None = None,
    server_name: str,
) -> None:
    runtime = _get_optional_runtime(request)
    if runtime is None:
        return
    store = getattr(runtime, "mcp_config_store", None)
    broker = getattr(runtime, "pubsub_broker", None)
    if store is not None:
        if action == "server_removed":
            await store.delete_server(server_name)
        elif config is not None:
            await store.upsert_server(config)
    if broker is not None:
        await broker.publish_mcp_sync({"action": action, "server_name": server_name})


async def _persist_and_broadcast_policy(
    request: Request,
    *,
    action: str,
    agent_name: str,
    policy: Any = None,
) -> None:
    runtime = _get_optional_runtime(request)
    if runtime is None:
        return
    store = getattr(runtime, "mcp_config_store", None)
    broker = getattr(runtime, "pubsub_broker", None)
    if store is not None:
        if action == "policy_removed":
            await store.delete_policy(agent_name)
        elif policy is not None:
            await store.upsert_policy(agent_name, policy)
    if broker is not None:
        await broker.publish_mcp_sync({"action": action, "agent_name": agent_name})


def create_mcp_router(
    *,
    get_mcp_manager: Callable[[Request], MCPManager] | None = None,
    prefix: str = "/api/v1/mcp",
    tags: list[str] | None = None,
) -> APIRouter:
    """Build a FastAPI `APIRouter` exposing runtime MCP management and observability endpoints."""
    resolver = get_mcp_manager or _default_get_mcp_manager
    router = APIRouter(
        prefix=prefix,
        tags=tags or ["mcp"],
        dependencies=[Depends(require_admin)],
    )

    @router.get("/servers", response_model=list[MCPServerStatusResponse])
    async def list_servers(
        mcp: MCPManager = Depends(resolver),
    ) -> list[dict[str, Any]]:
        """List all configured MCP servers with redacted config, health, and discovered tools."""
        return mcp.list_servers()

    @router.post(
        "/servers",
        response_model=MCPServerStatusResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def add_server(
        payload: MCPServerCreateRequest,
        request: Request,
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """Register and optionally connect a new MCP server at runtime and sync to all workers."""
        try:
            config = payload.to_server_config()
        except ConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        _validate_http_mcp_security(config, mcp.settings)

        try:
            await mcp.add_server(
                config,
                connect=payload.connect,
                replace=payload.replace,
            )
            await _persist_and_broadcast_server(
                request,
                action="server_added",
                config=config,
                server_name=config.name,
            )
            return mcp.get_server_status(config.name)
        except ConfigurationError as exc:
            code = (
                status.HTTP_409_CONFLICT
                if "already exists" in str(exc).lower()
                else status.HTTP_400_BAD_REQUEST
            )
            raise HTTPException(status_code=code, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to connect MCP server {payload.name!r}: {type(exc).__name__}: {exc}",
            ) from exc

    @router.get("/servers/{server_name}", response_model=MCPServerStatusResponse)
    async def get_server(
        server_name: str,
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """Return redacted config, live health, and tools for a single MCP server."""
        try:
            return mcp.get_server_status(server_name)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @router.delete("/servers/{server_name}")
    async def remove_server(
        server_name: str,
        request: Request,
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """Disconnect an MCP server, remove its tools, and broadcast removal to all workers."""
        removed = await mcp.remove_server(server_name)
        if not removed:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown MCP server {server_name!r}.",
            )
        await _persist_and_broadcast_server(
            request,
            action="server_removed",
            server_name=server_name,
        )
        return {"removed": True, "server_name": server_name}

    @router.post("/servers/{server_name}/reload", response_model=MCPServerStatusResponse)
    async def reload_server(
        server_name: str,
        request: Request,
        payload: MCPServerCreateRequest | None = None,
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """Zero-downtime reconnect of an MCP server and sync across workers."""
        new_cfg = None
        if payload is not None:
            try:
                new_cfg = payload.to_server_config()
            except ConfigurationError as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
            _validate_http_mcp_security(new_cfg, mcp.settings)
        try:
            await mcp.reload_server(server_name, new_config=new_cfg)
            effective_cfg = mcp._require_connection(server_name).config
            await _persist_and_broadcast_server(
                request,
                action="server_reloaded",
                config=effective_cfg,
                server_name=server_name,
            )
            return mcp.get_server_status(server_name)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to reload MCP server {server_name!r}: {type(exc).__name__}: {exc}",
            ) from exc

    @router.post("/servers/{server_name}/enable", response_model=MCPServerStatusResponse)
    async def enable_server(
        server_name: str,
        request: Request,
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """Enable a disabled MCP server, connect it, and sync across workers."""
        try:
            await mcp.enable_server(server_name, connect=True)
            effective_cfg = mcp._require_connection(server_name).config
            await _persist_and_broadcast_server(
                request,
                action="server_enabled",
                config=effective_cfg,
                server_name=server_name,
            )
            return mcp.get_server_status(server_name)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to enable MCP server {server_name!r}: {type(exc).__name__}: {exc}",
            ) from exc

    @router.post("/servers/{server_name}/disable", response_model=MCPServerStatusResponse)
    async def disable_server(
        server_name: str,
        request: Request,
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """Disable an MCP server, closing its session and syncing across workers."""
        try:
            await mcp.disable_server(server_name)
            effective_cfg = mcp._require_connection(server_name).config
            await _persist_and_broadcast_server(
                request,
                action="server_disabled",
                config=effective_cfg,
                server_name=server_name,
            )
            return mcp.get_server_status(server_name)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @router.post("/servers/{server_name}/refresh")
    async def refresh_server_tools(
        server_name: str,
        request: Request,
        payload: MCPRefreshRequest | None = None,
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """Force re-discovery of tools from one MCP server."""
        cache_mode = payload.cache_mode if payload is not None else "refresh"
        try:
            refreshed = await mcp.refresh_tools(server_name, cache_mode=cache_mode)
            runtime = _get_optional_runtime(request)
            if runtime is not None and getattr(runtime, "pubsub_broker", None) is not None:
                await runtime.pubsub_broker.publish_mcp_sync(
                    {"action": "tools_refreshed", "server_name": server_name}
                )
            return {"refreshed": refreshed}
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to refresh tools for {server_name!r}: {type(exc).__name__}: {exc}",
            ) from exc

    @router.post("/tools/refresh")
    async def refresh_all_tools(
        request: Request,
        payload: MCPRefreshRequest | None = None,
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """Force re-discovery of tools across all enabled MCP servers."""
        cache_mode = payload.cache_mode if payload is not None else "refresh"
        refreshed = await mcp.refresh_tools(None, cache_mode=cache_mode)
        runtime = _get_optional_runtime(request)
        if runtime is not None and getattr(runtime, "pubsub_broker", None) is not None:
            await runtime.pubsub_broker.publish_mcp_sync({"action": "tools_refreshed", "server_name": None})
        return {"refreshed": refreshed}

    @router.get("/servers/{server_name}/resources")
    async def list_server_resources(
        server_name: str,
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """List MCP 2.0 resources exposed by `server_name`."""
        try:
            resources = await mcp.list_resources(server_name)
            return {"server_name": server_name, "resources": resources}
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to list resources for {server_name!r}: {type(exc).__name__}: {exc}",
            ) from exc

    @router.get("/servers/{server_name}/resources/read")
    async def read_server_resource(
        server_name: str,
        uri: str = Query(..., min_length=1),
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """Read an MCP 2.0 resource by URI from `server_name`."""
        try:
            contents = await mcp.read_resource(server_name, uri)
            return {"server_name": server_name, "uri": uri, "contents": contents}
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to read resource {uri!r} from {server_name!r}: {type(exc).__name__}: {exc}",
            ) from exc

    @router.get("/tools", response_model=list[MCPToolSummary])
    async def list_mcp_tools(
        server_name: str | None = Query(default=None),
        agent_name: str | None = Query(default=None),
        query: str | None = Query(default=None),
        limit: int | None = Query(default=None, ge=1, le=256),
        mcp: MCPManager = Depends(resolver),
    ) -> list[dict[str, Any]]:
        """List discovered MCP tools, optionally filtered by server, agent ACL, and query ranking."""
        if agent_name:
            names = mcp.select_mcp_tool_names_for_agent(
                agent_name,
                query=query,
                limit=limit,
            )
            if server_name:
                names = [
                    n
                    for n in names
                    if (b := mcp.tool_registry.get(n)) is not None and b.server_name == server_name
                ]
        else:
            names = list(mcp.tool_registry.mcp_tool_names(server_name=server_name))
            if limit is not None:
                names = names[:limit]

        summaries: list[dict[str, Any]] = []
        for name in names:
            binding = mcp.tool_registry.get(name)
            if binding is None or binding.server_name is None:
                continue
            summaries.append(
                {
                    "name": binding.name,
                    "server_name": binding.server_name,
                    "upstream_name": binding.upstream_name,
                    "description": binding.tool.description or "",
                    "annotations": dict(binding.mcp_annotations),
                    "tags": list(binding.tags),
                }
            )
        return summaries

    @router.get("/health")
    async def get_all_health(
        request: Request,
        live: bool = Query(default=False),
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """Return cached or freshly probed health snapshots plus reported worker health."""
        if live:
            snaps = await mcp.check_all_health()
            report = {name: s.to_dict() for name, s in snaps.items()}
        else:
            report = mcp.health_report()
        overall = (
            "healthy"
            if all(item["status"] in ("healthy", "disabled", "unknown") for item in report.values())
            else "degraded"
        )
        worker_health: list[dict[str, Any]] = []
        runtime = _get_optional_runtime(request)
        if runtime is not None and getattr(runtime, "mcp_config_store", None) is not None:
            worker_health = await runtime.mcp_config_store.list_worker_health()
        return {"status": overall, "servers": report, "workers": worker_health}

    @router.get("/servers/{server_name}/health")
    async def check_server_health(
        server_name: str,
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """Run an immediate live health probe against a single MCP server."""
        try:
            snap = await mcp.check_server_health(server_name)
            return snap.to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @router.put("/policies/{agent_name}")
    async def set_agent_policy(
        agent_name: str,
        payload: MCPAgentPolicyRequest,
        request: Request,
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """Set or update a per-agent MCP access control policy at runtime and sync to workers."""
        policy = payload.to_policy()
        mcp.set_agent_policy(agent_name, policy)
        await _persist_and_broadcast_policy(
            request,
            action="policy_updated",
            agent_name=agent_name,
            policy=policy,
        )
        return {
            "agent_name": agent_name,
            "policy": {
                "allowed_servers": policy.allowed_servers,
                "denied_servers": list(policy.denied_servers),
                "allowed_tools": policy.allowed_tools,
                "denied_tools": list(policy.denied_tools),
                "read_only_only": policy.read_only_only,
                "allow_destructive": policy.allow_destructive,
            },
        }

    @router.delete("/policies/{agent_name}")
    async def remove_agent_policy(
        agent_name: str,
        request: Request,
        mcp: MCPManager = Depends(resolver),
    ) -> dict[str, Any]:
        """Remove a custom per-agent policy override and sync reset across workers."""
        mcp.access_controller.remove_policy(agent_name)
        await _persist_and_broadcast_policy(
            request,
            action="policy_removed",
            agent_name=agent_name,
        )
        return {"agent_name": agent_name, "reset_to_default": True}

    return router
