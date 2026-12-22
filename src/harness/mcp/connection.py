"""Single MCP 2.0 server connection lifecycle, tool discovery, and resilient execution."""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
import warnings
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from fastmcp.client import Client as FastMCPClient
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.errors import GraphInterrupt

from harness.core.config import RunContext
from harness.core.events import emit_custom_event
from harness.core.settings import Settings
from harness.mcp.access import MCPAccessController
from harness.mcp.auth import AuthResolver, ResolvedAuth
from harness.mcp.config import MCPCacheMode, MCPServerConfig
from harness.mcp.filtering import apply_static_tool_filter
from harness.mcp.health import CircuitBreaker, ServerHealthSnapshot
from harness.mcp.hitl import HITLGate
from harness.mcp.results import ConvertedMCPResult, convert_mcp_call_result
from harness.mcp.transports import SharedHTTPPool, build_fastmcp_client
from harness.tools.registry import ToolContext, ToolOutcome

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from langchain.mcp.elicitation import (
        _arm_for_interrupts,
        _call_tool_with_interrupts,
        _drives_interrupts,
    )
    from langchain.mcp.tools import _normalize_mcp_schema

logger = logging.getLogger(__name__)

ConnectionState = Literal[
    "disconnected",
    "connecting",
    "connected",
    "degraded",
    "reconnecting",
    "disabled",
    "closed",
]

_SAFE_TOOL_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _sanitize_tool_segment(raw: str) -> str:
    cleaned = _SAFE_TOOL_CHARS_RE.sub("_", raw.strip()).strip("_")
    return cleaned or "tool"


def _extract_mcp_annotations(tool: Any) -> dict[str, Any]:
    ann = getattr(tool, "annotations", None)
    if ann is None:
        return {}
    if hasattr(ann, "model_dump"):
        return dict(ann.model_dump(exclude_none=True))
    if isinstance(ann, dict):
        return dict(ann)
    return {}


@dataclass(frozen=True, slots=True)
class DiscoveredMCPTool:
    """Metadata and LangChain schema for a single tool discovered from an MCP server."""

    server_name: str
    upstream_name: str
    registered_name: str
    description: str
    input_schema: dict[str, Any]
    annotations: dict[str, Any]
    meta: dict[str, Any] | None
    server_info: dict[str, Any] | None
    tags: tuple[str, ...]
    langchain_tool: BaseTool


class MCPServerConnection:
    """Manages an isolated connection, discovery cache, health, and tool calls for one MCP server."""

    def __init__(
        self,
        config: MCPServerConfig,
        *,
        settings: Settings,
        auth_resolver: AuthResolver,
        shared_pool: SharedHTTPPool,
        access_controller: MCPAccessController,
        hitl_gate: HITLGate,
        on_tools_changed: Any = None,
    ) -> None:
        self._config = config
        self._settings = settings
        self._auth_resolver = auth_resolver
        self._shared_pool = shared_pool
        self._access_controller = access_controller
        self._hitl_gate = hitl_gate
        self._on_tools_changed = on_tools_changed

        self._state: ConnectionState = "disabled" if not config.enabled else "disconnected"
        self._client: FastMCPClient[Any] | None = None
        self._user_clients: dict[str, FastMCPClient[Any]] = {}
        self._discovered: dict[str, DiscoveredMCPTool] = {}
        self._server_info: dict[str, Any] | None = None
        self._protocol_era: str = "unknown"
        self._lifecycle_lock = asyncio.Lock()

        max_conc = (
            config.max_concurrent_calls
            if config.max_concurrent_calls is not None
            else settings.mcp_max_concurrent_calls_per_server
        )
        self._semaphore = asyncio.Semaphore(max_conc)
        self._circuit = CircuitBreaker(
            failure_threshold=settings.mcp_circuit_failure_threshold,
            recovery_timeout_s=settings.mcp_circuit_recovery_timeout_s,
        )
        self._health = ServerHealthSnapshot(
            server_name=config.name,
            status="disabled" if not config.enabled else "unknown",
            connection_state=self._state,
        )

    @property
    def name(self) -> str:
        return self._config.name

    @property
    def config(self) -> MCPServerConfig:
        return self._config

    @property
    def state(self) -> ConnectionState:
        return self._state

    @property
    def circuit(self) -> CircuitBreaker:
        return self._circuit

    @property
    def discovered_tools(self) -> dict[str, DiscoveredMCPTool]:
        return dict(self._discovered)

    def health_snapshot(self) -> ServerHealthSnapshot:
        """Return a fresh snapshot of this server's health and telemetry."""
        self._health.connection_state = self._state
        self._health.circuit_state = self._circuit.state
        self._health.consecutive_failures = self._circuit.consecutive_failures
        self._health.tool_count = len(self._discovered)
        self._health.protocol_era = self._protocol_era
        return self._health

    def _build_message_handler(self) -> Any:
        if self._on_tools_changed is None:
            return None

        async def _handler(message: Any) -> None:
            method = getattr(message, "method", None)
            if method is None:
                root = getattr(message, "root", None)
                method = getattr(root, "method", None)
            if method == "notifications/tools/list_changed":
                try:
                    asyncio.create_task(self._on_tools_changed(self.name))
                except Exception as exc:
                    logger.debug("tools/list_changed handler error for %s: %s", self.name, exc)

        return _handler

    def _build_client(self, resolved_auth: ResolvedAuth | None) -> FastMCPClient[Any]:
        resolved_env = (
            self._auth_resolver.resolve_stdio_env(self._config)
            if self._config.transport == "stdio"
            else None
        )
        client = build_fastmcp_client(
            self._config,
            resolved_auth=resolved_auth,
            shared_pool=self._shared_pool,
            resolved_env=resolved_env,
            default_timeout_s=self._settings.mcp_tool_timeout_s,
            default_connect_timeout_s=self._settings.mcp_connect_timeout_s,
            message_handler=self._build_message_handler(),
        )
        _arm_for_interrupts(client)
        return client

    @staticmethod
    def _is_client_alive(client: FastMCPClient[Any] | None) -> bool:
        if client is None:
            return False
        is_conn = getattr(client, "is_connected", None)
        if callable(is_conn):
            try:
                return bool(is_conn())
            except Exception:
                return False
        return True

    async def _close_single_client(self, client: FastMCPClient[Any]) -> None:
        try:
            await client.__aexit__(None, None, None)
        except Exception as exc:
            logger.debug("Error exiting MCP client for %s: %s", self.name, exc)
        # Ensure keep_alive=True stdio subprocesses are terminated cleanly on reload/shutdown
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            try:
                await close_fn()
            except Exception as exc:
                logger.debug("Error closing MCP client transport for %s: %s", self.name, exc)

    def _capture_protocol_metadata(self, client: FastMCPClient[Any]) -> None:
        info = getattr(client, "server_info", None)
        if info is not None and hasattr(info, "model_dump"):
            self._server_info = dict(info.model_dump(exclude_none=True))
        elif isinstance(info, dict):
            self._server_info = dict(info)

        proto = getattr(client, "protocol_version", None)
        if proto:
            self._protocol_era = str(proto)
        elif self._config.transport == "sse" or self._config.protocol_mode == "legacy":
            self._protocol_era = "legacy"
        else:
            self._protocol_era = self._config.protocol_mode

    async def connect(self, *, run_ctx: RunContext | None = None) -> list[DiscoveredMCPTool]:
        """Connect to the MCP server and discover its tools."""
        async with self._lifecycle_lock:
            if not self._config.enabled:
                self._state = "disabled"
                self._health.status = "disabled"
                return []

            self._state = "connecting"
            start = time.perf_counter()
            try:
                # Per-user auth servers cannot connect globally without a user RunContext;
                # mark them ready for per-user discovery/invocation if run_ctx is absent.
                if self._config.auth.type == "per_user" and run_ctx is None:
                    self._state = "connected"
                    self._health.status = "healthy"
                    self._health.last_checked_at = _utc_now_iso()
                    self._health.last_error = None
                    return []

                resolved_auth = await self._auth_resolver.resolve(self._config, run_ctx=run_ctx)
                await self._close_clients_unlocked()
                client = self._build_client(resolved_auth)
                await client.__aenter__()
                self._client = client
                self._capture_protocol_metadata(client)

                tools = await self._discover_tools_unlocked(
                    client,
                    cache_mode=self._config.cache_mode,
                )
                latency_ms = (time.perf_counter() - start) * 1000.0
                self._state = "connected"
                self._circuit.record_success()
                self._health.status = "healthy"
                self._health.last_error = None
                self._health.last_checked_at = _utc_now_iso()
                self._health.record_latency(latency_ms)

                emit_custom_event(
                    "mcp_server_connected",
                    {
                        "server": self.name,
                        "transport": self._config.transport,
                        "protocol_era": self._protocol_era,
                        "tool_count": len(tools),
                        "latency_ms": round(latency_ms, 2),
                    },
                )
                return tools

            except Exception as exc:
                self._state = "degraded"
                self._circuit.record_failure()
                self._health.status = "unhealthy"
                self._health.last_error = f"{type(exc).__name__}: {exc}"
                self._health.last_checked_at = _utc_now_iso()
                await self._close_clients_unlocked()
                emit_custom_event(
                    "mcp_server_connect_failed",
                    {
                        "server": self.name,
                        "transport": self._config.transport,
                        "error": self._health.last_error,
                    },
                )
                raise

    async def discover_tools(
        self,
        *,
        cache_mode: MCPCacheMode | None = None,
        run_ctx: RunContext | None = None,
    ) -> list[DiscoveredMCPTool]:
        """Refresh and return the filtered catalog of tools advertised by this server."""
        async with self._lifecycle_lock:
            if not self._config.enabled:
                return []
            client = await self._ensure_client_unlocked(run_ctx=run_ctx)
            mode = cache_mode or self._config.cache_mode
            return await self._discover_tools_unlocked(client, cache_mode=mode)

    async def _ensure_client_unlocked(
        self,
        *,
        run_ctx: RunContext | None = None,
    ) -> FastMCPClient[Any]:
        if self._config.auth.type == "per_user":
            if run_ctx is None:
                raise RuntimeError(
                    f"MCP server {self.name!r} uses per_user auth and requires a RunContext."
                )
            existing = self._user_clients.get(run_ctx.user_id)
            if self._is_client_alive(existing):
                assert existing is not None
                return existing
            if existing is not None:
                self._user_clients.pop(run_ctx.user_id, None)
                await self._close_single_client(existing)
            resolved_auth = await self._auth_resolver.resolve(self._config, run_ctx=run_ctx)
            client = self._build_client(resolved_auth)
            await client.__aenter__()
            self._capture_protocol_metadata(client)
            self._user_clients[run_ctx.user_id] = client
            return client

        if self._client is not None and not self._is_client_alive(self._client):
            self._state = "reconnecting"
            stale = self._client
            self._client = None
            await self._close_single_client(stale)

        if self._client is None:
            resolved_auth = await self._auth_resolver.resolve(self._config, run_ctx=run_ctx)
            client = self._build_client(resolved_auth)
            await client.__aenter__()
            self._capture_protocol_metadata(client)
            self._client = client
            self._state = "connected"
        return self._client

    async def _discover_tools_unlocked(
        self,
        client: FastMCPClient[Any],
        *,
        cache_mode: MCPCacheMode,
    ) -> list[DiscoveredMCPTool]:
        raw_tools = await client.list_tools(cache_mode=cache_mode)
        filtered = apply_static_tool_filter(raw_tools, self._config.tool_filter)
        sep = self._settings.mcp_tool_name_separator
        prefix = self._config.effective_prefix

        new_catalog: dict[str, DiscoveredMCPTool] = {}
        for raw_tool in filtered:
            upstream_name = str(raw_tool.name)
            safe_upstream = _sanitize_tool_segment(upstream_name)
            registered_name = f"{prefix}{sep}{safe_upstream}"
            # Disambiguate rare upstream sanitization collisions within the same server
            if registered_name in new_catalog:
                suffix = 2
                while f"{registered_name}_{suffix}" in new_catalog:
                    suffix += 1
                registered_name = f"{registered_name}_{suffix}"

            annotations = _extract_mcp_annotations(raw_tool)
            input_schema = _normalize_mcp_schema(dict(getattr(raw_tool, "input_schema", None) or {}))
            tool_meta = getattr(raw_tool, "meta", None)
            lc_tool = self._build_langchain_tool(
                registered_name=registered_name,
                upstream_name=upstream_name,
                description=str(getattr(raw_tool, "description", None) or f"MCP tool {upstream_name} from {self.name}"),
                input_schema=input_schema,
                annotations=annotations,
                tool_meta=tool_meta,
            )
            discovered = DiscoveredMCPTool(
                server_name=self.name,
                upstream_name=upstream_name,
                registered_name=registered_name,
                description=lc_tool.description,
                input_schema=input_schema,
                annotations=annotations,
                meta=dict(tool_meta) if isinstance(tool_meta, dict) else None,
                server_info=dict(self._server_info) if self._server_info else None,
                tags=self._config.tags,
                langchain_tool=lc_tool,
            )
            new_catalog[registered_name] = discovered

        self._discovered = new_catalog
        self._health.tool_count = len(new_catalog)
        return list(new_catalog.values())

    def _build_langchain_tool(
        self,
        *,
        registered_name: str,
        upstream_name: str,
        description: str,
        input_schema: dict[str, Any],
        annotations: dict[str, Any],
        tool_meta: Any,
    ) -> BaseTool:
        """Build a standard LangChain `StructuredTool` representing this MCP tool."""
        metadata: dict[str, Any] = {
            "mcp": {
                "server_name": self.name,
                "upstream_name": upstream_name,
                "registered_name": registered_name,
                "transport": self._config.transport,
                "tags": list(self._config.tags),
                "tool": {
                    "annotations": dict(annotations),
                    **({"_meta": tool_meta} if tool_meta is not None else {}),
                },
                **({"server": dict(self._server_info)} if self._server_info else {}),
            }
        }

        async def _direct_call(**arguments: Any) -> Any:
            outcome = await self.execute_tool(
                registered_name=registered_name,
                upstream_name=upstream_name,
                args=arguments,
                annotations=annotations,
                ctx=ToolContext(),
            )
            return outcome.content

        return StructuredTool(
            name=registered_name,
            description=description,
            args_schema=input_schema,
            coroutine=_direct_call,
            metadata=metadata,
        )

    async def execute_tool(
        self,
        *,
        registered_name: str,
        upstream_name: str,
        args: dict[str, Any],
        annotations: dict[str, Any],
        ctx: ToolContext,
    ) -> ToolOutcome:
        """Execute an MCP tool with ACL, CircuitBreaker, HITL, concurrency, retry, and multimodal handling."""
        if not self._config.enabled or self._state in ("disabled", "closed"):
            return ToolOutcome(
                content=f"MCP server {self.name!r} is currently {self._state}.",
                status="error",
            )

        agent_name = ctx.agent_name or "orchestrator"
        # 1. Per-agent RBAC check (defense-in-depth alongside ToolRegistry)
        spec_policy = None
        spec_servers: tuple[str, ...] = ()
        if agent_name != "orchestrator" and ctx.subagent_registry is not None:
            spec = ctx.subagent_registry.get(agent_name)
            if spec is not None:
                spec_policy = getattr(spec, "mcp_policy", None)
                spec_servers = getattr(spec, "mcp_servers", ())
        self._access_controller.assert_access(
            agent_name=agent_name,
            server_name=self.name,
            registered_tool_name=registered_name,
            upstream_tool_name=upstream_name,
            annotations=annotations,
            spec_policy=spec_policy,
            spec_servers=spec_servers,
        )

        # 2. Circuit breaker check
        if not self._circuit.allow_request():
            return ToolOutcome(
                content=(
                    f"MCP server {self.name!r} circuit breaker is OPEN after "
                    f"{self._circuit.consecutive_failures} consecutive failures. "
                    "Retry after recovery timeout or check server health."
                ),
                status="error",
            )

        # 3. Pre-execution HITL approval gate (reuse pre-flight authorization when provided
        #    by execute_orchestrator_tool_calls to prevent multi-tool replay side effects)
        preauth = (
            ctx.preauthorized_hitl.get(ctx.tool_call_id)
            if ctx.tool_call_id and isinstance(ctx.preauthorized_hitl, dict)
            else None
        )
        if preauth is not None:
            gate_res = preauth
        else:
            gate_res = await self._hitl_gate.authorize(
                server_name=self.name,
                tool_name=registered_name,
                upstream_tool_name=upstream_name,
                args=dict(args),
                annotations=annotations,
                agent_name=agent_name,
                approved_calls=ctx.approved_calls,
                server_hitl_mode=self._config.hitl_mode,
                server_require_patterns=self._config.require_approval_tools,
                server_auto_approve_patterns=self._config.auto_approve_tools,
            )
        if not gate_res.approved:
            return ToolOutcome(
                content=gate_res.rejection_message or f"MCP tool {registered_name!r} was rejected.",
                status="error",
            )

        effective_args = gate_res.effective_args
        state_update: dict[str, Any] = {}
        if gate_res.approved_call_record is not None:
            existing_approved = list(ctx.approved_calls or [])
            existing_approved.append(gate_res.approved_call_record)
            state_update["approved_calls"] = existing_approved

        # 4. Execute with bounded concurrency, timeout, safe retry, and MCP 2.0 elicitation
        timeout_s = (
            self._config.tool_timeout_s
            if self._config.tool_timeout_s is not None
            else self._settings.mcp_tool_timeout_s
        )
        can_retry = (
            bool(annotations.get("read_only_hint", False))
            or bool(annotations.get("idempotent_hint", False))
            or self._config.retry.retry_non_idempotent
        )
        max_attempts = self._config.retry.max_attempts if can_retry else 1

        emit_custom_event(
            "mcp_tool_called",
            {
                "server": self.name,
                "tool": registered_name,
                "upstream_tool": upstream_name,
                "agent_name": agent_name,
            },
        )
        self._health.total_calls += 1
        start = time.perf_counter()

        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                async with self._semaphore:
                    client = await self._get_active_client(run_ctx=ctx.run_ctx)
                    raw_result = await asyncio.wait_for(
                        self._invoke_client_tool(client, upstream_name, effective_args),
                        timeout=timeout_s,
                    )

                latency_ms = (time.perf_counter() - start) * 1000.0
                self._circuit.record_success()
                self._state = "connected"
                self._health.status = "healthy"
                self._health.last_error = None
                self._health.last_checked_at = _utc_now_iso()
                self._health.record_latency(latency_ms)

                converted: ConvertedMCPResult = convert_mcp_call_result(
                    raw_result,
                    multimodal_enabled=self._settings.mcp_multimodal_enabled,
                    max_inline_bytes=self._settings.mcp_max_inline_bytes,
                )
                emit_custom_event(
                    "mcp_tool_succeeded" if converted.status == "success" else "mcp_tool_failed",
                    {
                        "server": self.name,
                        "tool": registered_name,
                        "status": converted.status,
                        "has_multimodal": converted.has_multimodal,
                        "latency_ms": round(latency_ms, 2),
                    },
                )
                return ToolOutcome(
                    content=converted.content,
                    artifact=converted.artifact,
                    status=converted.status,
                    state_update=state_update,
                )

            except GraphInterrupt:
                # Never swallow or retry a LangGraph interrupt (HITL / MCP 2.0 elicitation).
                raise

            except Exception as exc:
                last_exc = exc
                # Reset potentially broken client session before next attempt so auto-reconnect succeeds
                async with self._lifecycle_lock:
                    if not self._is_client_alive(self._client):
                        await self._close_clients_unlocked()
                if attempt < max_attempts:
                    delay = min(
                        self._config.retry.max_delay_s,
                        self._config.retry.base_delay_s * (2 ** (attempt - 1)),
                    )
                    jitter = delay * self._config.retry.jitter_ratio * random.random()
                    await asyncio.sleep(delay + jitter)
                    continue

        self._health.failed_calls += 1
        circuit_state = self._circuit.record_failure()
        self._state = "degraded"
        self._health.status = "unhealthy" if circuit_state == "open" else "degraded"
        self._health.last_error = f"{type(last_exc).__name__}: {last_exc}"
        self._health.last_checked_at = _utc_now_iso()

        emit_custom_event(
            "mcp_tool_failed",
            {
                "server": self.name,
                "tool": registered_name,
                "error": self._health.last_error,
                "circuit_state": circuit_state,
            },
        )
        return ToolOutcome(
            content=f"MCP tool {registered_name!r} failed on server {self.name!r}: {self._health.last_error}",
            status="error",
            state_update=state_update,
        )

    async def _get_active_client(self, *, run_ctx: RunContext | None) -> FastMCPClient[Any]:
        async with self._lifecycle_lock:
            return await self._ensure_client_unlocked(run_ctx=run_ctx)

    async def _invoke_client_tool(
        self,
        client: FastMCPClient[Any],
        upstream_name: str,
        arguments: dict[str, Any],
    ) -> Any:
        if _drives_interrupts(client):
            return await _call_tool_with_interrupts(client, upstream_name, arguments)
        return await client.call_tool(upstream_name, arguments, raise_on_error=False)

    async def check_health(self) -> ServerHealthSnapshot:
        """Probe server health using `ping()` with fallback to `list_tools(cache_mode='bypass')`."""
        if not self._config.enabled or self._state == "disabled":
            self._health.status = "disabled"
            self._health.connection_state = "disabled"
            self._health.last_checked_at = _utc_now_iso()
            return self.health_snapshot()

        if self._config.auth.type == "per_user" and self._client is None:
            self._health.status = "healthy"
            self._health.connection_state = self._state
            self._health.last_checked_at = _utc_now_iso()
            return self.health_snapshot()

        start = time.perf_counter()
        try:
            client = await self._get_active_client(run_ctx=None)
            ok = False
            try:
                ok = bool(await asyncio.wait_for(client.ping(), timeout=10.0))
            except Exception:
                # Modern stateless MCP 2.0 servers may not support stateful ping; fall back to discover/list.
                await asyncio.wait_for(client.list_tools(cache_mode="bypass"), timeout=15.0)
                ok = True

            latency_ms = (time.perf_counter() - start) * 1000.0
            if ok:
                self._circuit.record_success()
                self._state = "connected"
                self._health.status = "healthy"
                self._health.last_error = None
                self._health.record_latency(latency_ms)
            else:
                self._circuit.record_failure()
                self._state = "degraded"
                self._health.status = "degraded"
                self._health.last_error = "MCP ping returned False."
            self._health.last_checked_at = _utc_now_iso()
        except Exception as exc:
            c_state = self._circuit.record_failure()
            self._state = "degraded"
            self._health.status = "unhealthy" if c_state == "open" else "degraded"
            self._health.last_error = f"{type(exc).__name__}: {exc}"
            self._health.last_checked_at = _utc_now_iso()

        return self.health_snapshot()

    async def list_resources(self, *, run_ctx: RunContext | None = None) -> list[dict[str, Any]]:
        """List MCP 2.0 resources exposed by this server."""
        if not self._config.enabled:
            return []
        client = await self._get_active_client(run_ctx=run_ctx)
        raw = await client.list_resources()
        items: list[dict[str, Any]] = []
        for r in raw:
            if hasattr(r, "model_dump"):
                items.append(dict(r.model_dump(exclude_none=True)))
            elif isinstance(r, dict):
                items.append(dict(r))
            else:
                items.append({"uri": str(getattr(r, "uri", r)), "name": str(getattr(r, "name", ""))})
        return items

    async def read_resource(self, uri: str, *, run_ctx: RunContext | None = None) -> list[dict[str, Any]]:
        """Read an MCP 2.0 resource by URI from this server."""
        if not self._config.enabled:
            raise RuntimeError(f"MCP server {self.name!r} is disabled.")
        client = await self._get_active_client(run_ctx=run_ctx)
        raw = await client.read_resource(uri)
        blocks: list[dict[str, Any]] = []
        for item in raw:
            if hasattr(item, "model_dump"):
                blocks.append(dict(item.model_dump(exclude_none=True)))
            elif isinstance(item, dict):
                blocks.append(dict(item))
            else:
                blocks.append({"text": str(item)})
        return blocks

    async def close(self) -> None:
        """Cleanly close the MCP client, any per-user clients, and subprocesses."""
        async with self._lifecycle_lock:
            await self._close_clients_unlocked()
            self._state = "closed"
            self._health.connection_state = "closed"

    async def _close_clients_unlocked(self) -> None:
        clients: list[FastMCPClient[Any]] = []
        if self._client is not None:
            clients.append(self._client)
            self._client = None
        if self._user_clients:
            clients.extend(self._user_clients.values())
            self._user_clients.clear()

        for client in clients:
            await self._close_single_client(client)
