"""Per-agent Role-Based Access Control (RBAC) policies for MCP servers and tools."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any, Literal

ServerSelector = tuple[str, ...] | Literal["*"]
ToolSelectorPattern = tuple[str, ...] | Literal["*"]


def _matches_any(value: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(value, pat) for pat in patterns)


@dataclass(frozen=True, slots=True)
class MCPAccessPolicy:
    """Declarative access control policy restricting which MCP tools an agent may see or call.

    Evaluation order (deny always wins):
    1. `denied_servers` blocks the server unconditionally.
    2. `allowed_servers` must be `"*"` or contain `server_name` (supports globs).
    3. `denied_tools` blocks matching registered or upstream tool names.
    4. `allowed_tools` must be `"*"` or match either the registered or upstream tool name.
    5. `read_only_only=True` requires MCP annotation `read_only_hint=True`.
    6. `allow_destructive=False` blocks tools annotated with `destructive_hint=True`.
    """

    allowed_servers: ServerSelector = ()
    denied_servers: tuple[str, ...] = ()
    allowed_tools: ToolSelectorPattern = "*"
    denied_tools: tuple[str, ...] = ()
    read_only_only: bool = False
    allow_destructive: bool = False

    def allows(
        self,
        *,
        server_name: str,
        registered_tool_name: str,
        upstream_tool_name: str | None = None,
        annotations: Mapping[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """Return `(allowed, reason)` for a candidate MCP tool."""
        if self.denied_servers and _matches_any(server_name, self.denied_servers):
            return False, f"Server {server_name!r} is explicitly denied by MCPAccessPolicy."

        if self.allowed_servers != "*":
            if not self.allowed_servers or not _matches_any(server_name, self.allowed_servers):
                return (
                    False,
                    f"Server {server_name!r} is not in allowed_servers {self.allowed_servers!r}.",
                )

        candidate_names = [registered_tool_name]
        if upstream_tool_name and upstream_tool_name != registered_tool_name:
            candidate_names.append(upstream_tool_name)

        if self.denied_tools and any(
            _matches_any(name, self.denied_tools) for name in candidate_names
        ):
            return (
                False,
                f"Tool {registered_tool_name!r} is explicitly denied by MCPAccessPolicy.",
            )

        if self.allowed_tools != "*":
            if not self.allowed_tools or not any(
                _matches_any(name, self.allowed_tools) for name in candidate_names
            ):
                return (
                    False,
                    f"Tool {registered_tool_name!r} does not match allowed_tools {self.allowed_tools!r}.",
                )

        ann = dict(annotations or {})
        if self.read_only_only and not bool(ann.get("read_only_hint", False)):
            return (
                False,
                f"Tool {registered_tool_name!r} is not marked read_only_hint=True under read_only_only policy.",
            )

        if not self.allow_destructive and bool(ann.get("destructive_hint", False)):
            return (
                False,
                f"Tool {registered_tool_name!r} is marked destructive_hint=True and allow_destructive is False.",
            )

        return True, "allowed"


ORCHESTRATOR_DEFAULT_MCP_POLICY = MCPAccessPolicy(
    allowed_servers="*",
    allowed_tools="*",
    read_only_only=False,
    allow_destructive=True,
)

WORKER_DENY_ALL_MCP_POLICY = MCPAccessPolicy(
    allowed_servers=(),
    allowed_tools=(),
    read_only_only=False,
    allow_destructive=False,
)


def make_read_only_mcp_policy(
    servers: ServerSelector = "*",
    *,
    allowed_tools: ToolSelectorPattern = "*",
    denied_tools: tuple[str, ...] = (),
) -> MCPAccessPolicy:
    """Build a read-only MCPAccessPolicy that permits only `read_only_hint=True` tools."""
    return MCPAccessPolicy(
        allowed_servers=servers,
        allowed_tools=allowed_tools,
        denied_tools=denied_tools,
        read_only_only=True,
        allow_destructive=False,
    )


class MCPAccessController:
    """Manages per-agent `MCPAccessPolicy` mappings and enforces defense-in-depth checks."""

    def __init__(
        self,
        *,
        orchestrator_policy: MCPAccessPolicy = ORCHESTRATOR_DEFAULT_MCP_POLICY,
        default_worker_policy: MCPAccessPolicy = WORKER_DENY_ALL_MCP_POLICY,
        agent_policies: Mapping[str, MCPAccessPolicy] | None = None,
    ) -> None:
        self._orchestrator_policy = orchestrator_policy
        self._default_worker_policy = default_worker_policy
        self._agent_policies: dict[str, MCPAccessPolicy] = dict(agent_policies or {})

    def set_policy(self, agent_name: str, policy: MCPAccessPolicy) -> None:
        """Assign or replace the `MCPAccessPolicy` for a specific agent."""
        self._agent_policies[agent_name] = policy

    def remove_policy(self, agent_name: str) -> None:
        """Remove a custom policy override so `agent_name` falls back to its default."""
        self._agent_policies.pop(agent_name, None)

    def get_policy(
        self,
        agent_name: str,
        *,
        spec_policy: MCPAccessPolicy | None = None,
        spec_servers: tuple[str, ...] = (),
    ) -> MCPAccessPolicy:
        """Resolve the effective policy for `agent_name`.

        Precedence:
        1. Explicit runtime override registered in `MCPAccessController`
        2. `spec_policy` attached to a `SubAgentSpec`
        3. `spec_servers` opt-in list attached to a `SubAgentSpec` (non-destructive by default)
        4. Orchestrator default (for `"orchestrator"`) or `default_worker_policy` (deny-all opt-in)
        """
        if agent_name in self._agent_policies:
            return self._agent_policies[agent_name]
        if spec_policy is not None:
            return spec_policy
        if spec_servers:
            return MCPAccessPolicy(
                allowed_servers=tuple(spec_servers),
                allowed_tools="*",
                read_only_only=False,
                allow_destructive=False,
            )
        if agent_name == "orchestrator":
            return self._orchestrator_policy
        return self._default_worker_policy

    def check_access(
        self,
        *,
        agent_name: str,
        server_name: str,
        registered_tool_name: str,
        upstream_tool_name: str | None = None,
        annotations: Mapping[str, Any] | None = None,
        spec_policy: MCPAccessPolicy | None = None,
        spec_servers: tuple[str, ...] = (),
    ) -> tuple[bool, str]:
        """Return `(allowed, reason)` for `agent_name` invoking a specific MCP tool."""
        policy = self.get_policy(
            agent_name,
            spec_policy=spec_policy,
            spec_servers=spec_servers,
        )
        return policy.allows(
            server_name=server_name,
            registered_tool_name=registered_tool_name,
            upstream_tool_name=upstream_tool_name,
            annotations=annotations,
        )

    def assert_access(
        self,
        *,
        agent_name: str,
        server_name: str,
        registered_tool_name: str,
        upstream_tool_name: str | None = None,
        annotations: Mapping[str, Any] | None = None,
        spec_policy: MCPAccessPolicy | None = None,
        spec_servers: tuple[str, ...] = (),
    ) -> None:
        """Raise `PermissionError` if `agent_name` is not authorized to invoke this MCP tool."""
        allowed, reason = self.check_access(
            agent_name=agent_name,
            server_name=server_name,
            registered_tool_name=registered_tool_name,
            upstream_tool_name=upstream_tool_name,
            annotations=annotations,
            spec_policy=spec_policy,
            spec_servers=spec_servers,
        )
        if not allowed:
            raise PermissionError(
                f"Agent {agent_name!r} is not authorized to access MCP tool "
                f"{registered_tool_name!r} (server={server_name!r}): {reason}"
            )
