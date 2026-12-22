"""Orchestrator-only MCP inspection and refresh tools.

Mutating server lifecycle operations (`add_server`, `remove_server`, `reload_server`)
are intentionally restricted to the Python `MCPManager` API and the dedicated
`agent_server` FastAPI router so prompt injection cannot launch arbitrary stdio
subprocesses or connect to untrusted remote URLs.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from harness.filesystem.base import VFSSession
from harness.tools.registry import ToolContext


class ListMCPServersInput(BaseModel):
    """Input schema for `list_mcp_servers`."""

    include_tools: bool = Field(
        default=True,
        description="Whether to include the list of discovered tool names for each MCP server.",
    )


class CheckMCPHealthInput(BaseModel):
    """Input schema for `check_mcp_health`."""

    server_name: str | None = Field(
        default=None,
        description="Optional specific MCP server name to probe. Omit to probe all registered servers.",
    )


class RefreshMCPToolsInput(BaseModel):
    """Input schema for `refresh_mcp_tools`."""

    server_name: str | None = Field(
        default=None,
        description="Optional specific MCP server name to refresh. Omit to refresh all enabled servers.",
    )


def _require_mcp_manager(ctx: ToolContext) -> Any:
    if ctx.mcp_manager is None:
        raise RuntimeError(
            "No MCPManager is attached to ToolContext. Pass `mcp_manager` when invoking tools."
        )
    return ctx.mcp_manager


async def execute_list_mcp_servers(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> str:
    """List connected/registered MCP servers, their health status, and discovered tools."""
    del session
    if ctx.mcp_manager is None:
        return json.dumps({"servers": [], "note": "MCPManager is not configured."})
    raw_inc = args.get("include_tools", True)
    if isinstance(raw_inc, str):
        include_tools = raw_inc.strip().lower() not in ("false", "0", "no", "off", "")
    else:
        include_tools = bool(raw_inc)
    servers = ctx.mcp_manager.list_servers()
    if not include_tools:
        for entry in servers:
            entry.pop("tools", None)
    return json.dumps({"servers": servers}, indent=2)


async def execute_check_mcp_health(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> str:
    """Run live health probes on one or all registered MCP servers."""
    del session
    manager = _require_mcp_manager(ctx)
    server_name = args.get("server_name")
    if server_name:
        snap = await manager.check_server_health(str(server_name).strip())
        return json.dumps({"health": {snap.server_name: snap.to_dict()}}, indent=2)
    snaps = await manager.check_all_health()
    return json.dumps(
        {"health": {name: s.to_dict() for name, s in snaps.items()}},
        indent=2,
    )


async def execute_refresh_mcp_tools(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> str:
    """Force re-discovery of tools from one or all enabled MCP servers."""
    del session
    manager = _require_mcp_manager(ctx)
    server_name = args.get("server_name")
    clean_name = str(server_name).strip() if server_name else None
    refreshed = await manager.refresh_tools(clean_name, cache_mode="refresh", run_ctx=ctx.run_ctx)
    return json.dumps({"refreshed_tools": refreshed}, indent=2)


def _noop_sync(*args: Any, **kwargs: Any) -> str:
    raise RuntimeError("MCP management tools must be invoked via ToolRegistry.execute().")


list_mcp_servers_tool: BaseTool = StructuredTool.from_function(
    func=_noop_sync,
    name="list_mcp_servers",
    description=(
        "List all configured external MCP servers, their transport, health status, "
        "and dynamically discovered tools."
    ),
    args_schema=ListMCPServersInput,
)

check_mcp_health_tool: BaseTool = StructuredTool.from_function(
    func=_noop_sync,
    name="check_mcp_health",
    description=(
        "Run live MCP health checks (ping/discover) against one or all MCP servers "
        "and report latency, circuit-breaker state, and errors."
    ),
    args_schema=CheckMCPHealthInput,
)

refresh_mcp_tools_tool: BaseTool = StructuredTool.from_function(
    func=_noop_sync,
    name="refresh_mcp_tools",
    description=(
        "Refresh the discovered tool catalog from one or all enabled MCP servers, "
        "updating the ToolRegistry dynamically without restarting."
    ),
    args_schema=RefreshMCPToolsInput,
)


def get_mcp_management_tools() -> list[BaseTool]:
    """Return all orchestrator-only MCP inspection and refresh tools."""
    return [list_mcp_servers_tool, check_mcp_health_tool, refresh_mcp_tools_tool]
