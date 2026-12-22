"""Multi-server MCP 2.0 Manager: lifecycle, dynamic ToolRegistry sync, and runtime administration."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Sequence
from typing import Any

from langgraph.store.base import BaseStore

from harness.core.config import RunContext
from harness.core.events import emit_custom_event
from harness.core.settings import ConfigurationError, Settings
from harness.filesystem.base import VFSSession
from harness.mcp.access import (
    ORCHESTRATOR_DEFAULT_MCP_POLICY,
    WORKER_DENY_ALL_MCP_POLICY,
    MCPAccessController,
    MCPAccessPolicy,
)
from harness.mcp.auth import AuthResolver, CredentialProvider
from harness.mcp.config import (
    MCPCacheMode,
    MCPServerConfig,
    load_mcp_servers_from_json,
)
from harness.mcp.connection import DiscoveredMCPTool, MCPServerConnection
from harness.mcp.filtering import ToolCandidate, ToolSelector
from harness.mcp.health import HealthMonitor, ServerHealthSnapshot
from harness.mcp.hitl import ApprovalHandler, HITLGate, HITLPolicy
from harness.mcp.transports import SharedHTTPPool
from harness.tools.registry import ToolContext, ToolOutcome, ToolRegistry, get_tool_registry

logger = logging.getLogger(__name__)


class MCPManager:
    """Production lifecycle & runtime manager for multiple independent MCP 2.0 servers.

    Supports both `async with MCPManager(...) as mcp:` and FastAPI lifespan
    (`await mcp.startup()` / `await mcp.shutdown()`).
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        servers: Iterable[MCPServerConfig] | None = None,
        tool_registry: ToolRegistry | None = None,
        token_store: BaseStore | None = None,
        credential_provider: CredentialProvider | None = None,
        access_controller: MCPAccessController | None = None,
        hitl_gate: HITLGate | None = None,
        tool_selector: ToolSelector | None = None,
        embeddings: Any | None = None,
        auto_load_config: bool = True,
        start_health_monitor: bool = True,
    ) -> None:
        self._settings = settings or Settings()
        self._tool_registry = tool_registry or get_tool_registry()
        enc_key = (
            self._settings.mcp_token_encryption_key.get_secret_value()
            if self._settings.mcp_token_encryption_key is not None
            else None
        )
        self._auth_resolver = AuthResolver(
            token_store=token_store,
            credential_provider=credential_provider,
            encryption_key=enc_key,
            headless=self._settings.mcp_headless,
        )
        self._shared_pool = SharedHTTPPool()
        self._access_controller = access_controller or MCPAccessController(
            orchestrator_policy=ORCHESTRATOR_DEFAULT_MCP_POLICY,
            default_worker_policy=WORKER_DENY_ALL_MCP_POLICY,
        )
        self._hitl_gate = hitl_gate or HITLGate(
            default_policy=HITLPolicy(mode=self._settings.mcp_hitl_default_mode)
        )
        self._tool_selector = tool_selector or ToolSelector(
            max_tools=self._settings.mcp_max_tools_per_turn,
            embeddings=embeddings,
        )

        self._connections: dict[str, MCPServerConnection] = {}
        self._lock = asyncio.Lock()
        self._started = False
        self._start_health_monitor = start_health_monitor
        self._health_monitor = HealthMonitor(
            self.check_all_health,
            interval_s=self._settings.mcp_health_check_interval_s,
        )

        initial_configs: list[MCPServerConfig] = []
        if auto_load_config and self._settings.mcp_config_path:
            initial_configs.extend(load_mcp_servers_from_json(self._settings.mcp_config_path))
        if servers is not None:
            initial_configs.extend(servers)

        for cfg in initial_configs:
            self._connections[cfg.name] = self._make_connection(cfg)

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def tool_registry(self) -> ToolRegistry:
        return self._tool_registry

    @property
    def access_controller(self) -> MCPAccessController:
        return self._access_controller

    @property
    def hitl_gate(self) -> HITLGate:
        return self._hitl_gate

    @property
    def auth_resolver(self) -> AuthResolver:
        return self._auth_resolver

    @property
    def tool_selector(self) -> ToolSelector:
        return self._tool_selector

    @property
    def is_started(self) -> bool:
        return self._started

    def set_agent_policy(self, agent_name: str, policy: MCPAccessPolicy) -> None:
        """Configure per-agent MCP access control policy at runtime."""
        self._access_controller.set_policy(agent_name, policy)

    def set_approval_handler(self, handler: ApprovalHandler | None) -> None:
        """Attach or replace an async HITL approval callback."""
        self._hitl_gate.set_approval_handler(handler)

    def set_credential_provider(self, provider: CredentialProvider | None) -> None:
        """Attach or replace the per-user `CredentialProvider`."""
        self._auth_resolver.set_credential_provider(provider)

    async def _handle_tools_list_changed(self, server_name: str) -> None:
        """Refresh discovered tools automatically on MCP `notifications/tools/list_changed`."""
        if server_name not in self._connections:
            return
        try:
            await self.refresh_tools(server_name, cache_mode="refresh")
            emit_custom_event("mcp_tools_list_changed", {"server": server_name})
        except Exception as exc:
            logger.warning("Failed to refresh tools after list_changed for %s: %s", server_name, exc)

    def _make_connection(self, config: MCPServerConfig) -> MCPServerConnection:
        return MCPServerConnection(
            config,
            settings=self._settings,
            auth_resolver=self._auth_resolver,
            shared_pool=self._shared_pool,
            access_controller=self._access_controller,
            hitl_gate=self._hitl_gate,
            on_tools_changed=self._handle_tools_list_changed,
        )

    async def startup(self) -> MCPManager:
        """Connect all enabled MCP servers, discover tools, and start health monitoring."""
        if self._started:
            return self

        async with self._lock:
            names = list(self._connections.keys())

        if names:
            results = await asyncio.gather(
                *(self._connect_and_sync_server(name) for name in names),
                return_exceptions=True,
            )
            errors = [
                (name, res)
                for name, res in zip(names, results, strict=True)
                if isinstance(res, Exception)
            ]
            if errors and self._settings.mcp_fail_fast:
                first_name, first_err = errors[0]
                raise RuntimeError(
                    f"MCP startup failed for server {first_name!r} (fail_fast=True): {first_err}"
                ) from first_err
            for name, err in errors:
                logger.warning("MCP server %r failed during startup (continuing degraded): %s", name, err)

        self._started = True
        if self._start_health_monitor:
            self._health_monitor.start()
        return self

    async def shutdown(self) -> None:
        """Stop health monitoring, unregister MCP tools, close connections, and release HTTP pools."""
        await self._health_monitor.stop()
        async with self._lock:
            conns = list(self._connections.values())
        for conn in conns:
            self._tool_registry.unregister_server_tools(conn.name)
            await conn.close()
        await self._shared_pool.aclose()
        self._started = False

    async def __aenter__(self) -> MCPManager:
        return await self.startup()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        await self.shutdown()

    async def _connect_and_sync_server(
        self,
        server_name: str,
        *,
        run_ctx: RunContext | None = None,
    ) -> list[DiscoveredMCPTool]:
        conn = self._require_connection(server_name)
        if not conn.config.enabled:
            self._tool_registry.unregister_server_tools(server_name)
            return []
        tools = await conn.connect(run_ctx=run_ctx)
        self._sync_registry_for_connection(conn, tools)
        return tools

    def _sync_registry_for_connection(
        self,
        conn: MCPServerConnection,
        discovered: Sequence[DiscoveredMCPTool],
    ) -> list[str]:
        """Atomically replace all tools in `ToolRegistry` owned by `conn.name`."""
        self._tool_registry.unregister_server_tools(conn.name)
        registered_names: list[str] = []

        for item in discovered:
            reg_name = item.registered_name
            existing = self._tool_registry.get(reg_name)
            if existing is not None and existing.source == "native":
                logger.warning(
                    "Skipping MCP tool %r from server %r because it collides with a native Harness tool.",
                    reg_name,
                    conn.name,
                )
                continue
            if existing is not None and existing.source == "mcp" and existing.server_name != conn.name:
                # Cross-server tool collision guard: never hijack another server's tool name
                alt_name = f"{conn.name}__{reg_name}"
                suffix = 2
                while self._tool_registry.get(alt_name) is not None:
                    alt_name = f"{conn.name}__{reg_name}_{suffix}"
                    suffix += 1
                logger.warning(
                    "MCP tool %r from server %r collided with server %r; registering as %r.",
                    reg_name,
                    conn.name,
                    existing.server_name,
                    alt_name,
                )
                reg_name = alt_name
                lc_tool = item.langchain_tool.model_copy(update={"name": reg_name})
            else:
                lc_tool = item.langchain_tool

            def _make_executor(
                _conn: MCPServerConnection,
                _item: DiscoveredMCPTool,
                _reg_name: str,
            ) -> Any:
                async def _exec(
                    args: dict[str, Any],
                    session: VFSSession,
                    ctx: ToolContext,
                ) -> ToolOutcome:
                    del session
                    return await _conn.execute_tool(
                        registered_name=_reg_name,
                        upstream_name=_item.upstream_name,
                        args=args,
                        annotations=_item.annotations,
                        ctx=ctx,
                    )

                return _exec

            self._tool_registry.register(
                lc_tool,
                executor=_make_executor(conn, item, reg_name),
                worker_allowed=True,
                pass_context=True,
                source="mcp",
                server_name=conn.name,
                upstream_name=item.upstream_name,
                mcp_annotations=item.annotations,
                tags=item.tags,
            )
            registered_names.append(reg_name)

        return registered_names

    def _require_connection(self, server_name: str) -> MCPServerConnection:
        conn = self._connections.get(server_name)
        if conn is None:
            raise KeyError(
                f"Unknown MCP server {server_name!r}. Registered servers: {sorted(self._connections)}"
            )
        return conn

    # ------------------------------------------------------------------
    # Runtime Server Management (Zero-Restart)
    # ------------------------------------------------------------------

    async def add_server(
        self,
        config: MCPServerConfig,
        *,
        connect: bool = True,
        replace: bool = False,
        run_ctx: RunContext | None = None,
    ) -> ServerHealthSnapshot:
        """Register a new MCP server at runtime and optionally connect & sync its tools."""
        async with self._lock:
            if config.name in self._connections:
                if not replace:
                    raise ConfigurationError(
                        f"MCP server {config.name!r} already exists. Pass replace=True to overwrite."
                    )
                old_conn = self._connections.pop(config.name)
                self._tool_registry.unregister_server_tools(old_conn.name)
                await old_conn.close()

            conn = self._make_connection(config)
            self._connections[config.name] = conn

        emit_custom_event(
            "mcp_server_added",
            {"server": config.name, "transport": config.transport, "enabled": config.enabled},
        )
        if connect and config.enabled:
            await self._connect_and_sync_server(config.name, run_ctx=run_ctx)
        return conn.health_snapshot()

    async def remove_server(self, server_name: str) -> bool:
        """Close an MCP server connection and remove all its dynamically registered tools."""
        async with self._lock:
            conn = self._connections.pop(server_name, None)
        if conn is None:
            return False
        self._tool_registry.unregister_server_tools(server_name)
        await conn.close()
        emit_custom_event("mcp_server_removed", {"server": server_name})
        return True

    async def reload_server(
        self,
        server_name: str,
        *,
        new_config: MCPServerConfig | None = None,
        run_ctx: RunContext | None = None,
    ) -> ServerHealthSnapshot:
        """Zero-downtime reconnect of an MCP server (connects new session before swapping old)."""
        async with self._lock:
            old_conn = self._require_connection(server_name)
            cfg = new_config or old_conn.config
            if cfg.name != server_name:
                raise ConfigurationError(
                    f"Cannot reload {server_name!r} with mismatched config name {cfg.name!r}."
                )
            new_conn = self._make_connection(cfg)

        discovered: list[DiscoveredMCPTool] = []
        if cfg.enabled:
            try:
                discovered = await new_conn.connect(run_ctx=run_ctx)
            except Exception:
                await new_conn.close()
                raise

        async with self._lock:
            self._connections[server_name] = new_conn
            if cfg.enabled:
                self._sync_registry_for_connection(new_conn, discovered)
            else:
                self._tool_registry.unregister_server_tools(server_name)

        await old_conn.close()
        emit_custom_event("mcp_server_reloaded", {"server": server_name})
        return new_conn.health_snapshot()

    async def enable_server(
        self,
        server_name: str,
        *,
        connect: bool = True,
    ) -> ServerHealthSnapshot:
        """Enable a disabled MCP server and connect it."""
        conn = self._require_connection(server_name)
        updated = conn.config.model_copy(update={"enabled": True})
        return await self.add_server(updated, connect=connect, replace=True)

    async def disable_server(self, server_name: str) -> ServerHealthSnapshot:
        """Disable an MCP server, closing its session and unregistering all its tools."""
        conn = self._require_connection(server_name)
        updated = conn.config.model_copy(update={"enabled": False})
        return await self.add_server(updated, connect=False, replace=True)

    async def refresh_tools(
        self,
        server_name: str | None = None,
        *,
        cache_mode: MCPCacheMode = "refresh",
        run_ctx: RunContext | None = None,
    ) -> dict[str, list[str]]:
        """Re-discover tools for one or all enabled servers and sync `ToolRegistry`."""
        names = [server_name] if server_name is not None else list(self._connections.keys())
        updated: dict[str, list[str]] = {}
        for name in names:
            conn = self._require_connection(name)
            if not conn.config.enabled:
                self._tool_registry.unregister_server_tools(name)
                updated[name] = []
                continue
            tools = await conn.discover_tools(cache_mode=cache_mode, run_ctx=run_ctx)
            updated[name] = self._sync_registry_for_connection(conn, tools)
        return updated

    # ------------------------------------------------------------------
    # Inspection, Health, and Query-Aware Tool Selection
    # ------------------------------------------------------------------

    def list_servers(self) -> list[dict[str, Any]]:
        """Return redacted config + live health summary for every registered MCP server."""
        entries: list[dict[str, Any]] = []
        for name in sorted(self._connections):
            conn = self._connections[name]
            entries.append(
                {
                    "config": conn.config.redacted_dict(),
                    "health": conn.health_snapshot().to_dict(),
                    "tools": sorted(conn.discovered_tools.keys()),
                }
            )
        return entries

    def get_server_status(self, server_name: str) -> dict[str, Any]:
        """Return redacted config, live health, and discovered tools for one server."""
        conn = self._require_connection(server_name)
        return {
            "config": conn.config.redacted_dict(),
            "health": conn.health_snapshot().to_dict(),
            "tools": sorted(conn.discovered_tools.keys()),
        }

    async def check_server_health(self, server_name: str) -> ServerHealthSnapshot:
        """Run an immediate health probe on a single MCP server."""
        conn = self._require_connection(server_name)
        return await conn.check_health()

    async def check_all_health(self) -> dict[str, ServerHealthSnapshot]:
        """Run health probes concurrently across all registered MCP servers."""
        names = sorted(self._connections.keys())
        if not names:
            return {}
        snaps = await asyncio.gather(
            *(self._connections[n].check_health() for n in names)
        )
        return dict(zip(names, snaps, strict=True))

    def health_report(self) -> dict[str, dict[str, Any]]:
        """Return cached health snapshots without triggering network probes."""
        return {
            name: self._connections[name].health_snapshot().to_dict()
            for name in sorted(self._connections)
        }

    async def list_resources(
        self,
        server_name: str,
        *,
        run_ctx: RunContext | None = None,
    ) -> list[dict[str, Any]]:
        """List MCP 2.0 resources exposed by `server_name`."""
        conn = self._require_connection(server_name)
        return await conn.list_resources(run_ctx=run_ctx)

    async def read_resource(
        self,
        server_name: str,
        uri: str,
        *,
        run_ctx: RunContext | None = None,
    ) -> list[dict[str, Any]]:
        """Read an MCP 2.0 resource by URI from `server_name`."""
        conn = self._require_connection(server_name)
        return await conn.read_resource(uri, run_ctx=run_ctx)

    def select_mcp_tool_names_for_agent(
        self,
        agent_name: str,
        *,
        query: str | None = None,
        limit: int | None = None,
        pinned_tools: Iterable[str] = (),
        spec_policy: MCPAccessPolicy | None = None,
        spec_servers: tuple[str, ...] = (),
    ) -> list[str]:
        """Return authorized, query-ranked MCP tool names for `agent_name`."""
        candidates: list[ToolCandidate] = []
        for name in self._tool_registry.mcp_tool_names():
            binding = self._tool_registry.get(name)
            if binding is None or binding.server_name is None:
                continue
            allowed, _ = self._access_controller.check_access(
                agent_name=agent_name,
                server_name=binding.server_name,
                registered_tool_name=binding.name,
                upstream_tool_name=binding.upstream_name,
                annotations=binding.mcp_annotations,
                spec_policy=spec_policy,
                spec_servers=spec_servers,
            )
            if not allowed:
                continue
            candidates.append(
                ToolCandidate(
                    name=binding.name,
                    description=binding.tool.description or "",
                    server_name=binding.server_name,
                    tags=binding.tags,
                )
            )

        return self._tool_selector.select(
            candidates,
            query=query,
            limit=limit,
            pinned_names=pinned_tools,
        )
