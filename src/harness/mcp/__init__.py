"""Production-ready MCP 2.0 integration package for the Custom AI Harness."""

from __future__ import annotations

from harness.mcp.access import (
    ORCHESTRATOR_DEFAULT_MCP_POLICY,
    WORKER_DENY_ALL_MCP_POLICY,
    MCPAccessController,
    MCPAccessPolicy,
    make_read_only_mcp_policy,
)
from harness.mcp.auth import (
    AuthResolver,
    BaseStoreTokenStorage,
    CredentialProvider,
    MCPAuthError,
    ResolvedAuth,
    interpolate_env_template,
    resolve_env_map,
)
from harness.mcp.config import (
    MCPAuthConfig,
    MCPAuthType,
    MCPCacheMode,
    MCPHITLMode,
    MCPProtocolMode,
    MCPRetryConfig,
    MCPServerConfig,
    MCPServersFileConfig,
    MCPToolFilterConfig,
    MCPTransportType,
    load_mcp_servers_from_json,
)
from harness.mcp.connection import ConnectionState, DiscoveredMCPTool, MCPServerConnection
from harness.mcp.filtering import ToolCandidate, ToolSelector, apply_static_tool_filter
from harness.mcp.health import (
    CircuitBreaker,
    CircuitState,
    HealthMonitor,
    HealthState,
    ServerHealthSnapshot,
)
from harness.mcp.hitl import (
    HITL_INTERRUPT_TYPE,
    ApprovalDecision,
    ApprovalHandler,
    ApprovalPredicate,
    ApprovalRequest,
    HITLGate,
    HITLGateResult,
    HITLPolicy,
    compute_call_fingerprint,
)
from harness.mcp.manager import MCPManager
from harness.mcp.results import (
    ConvertedMCPResult,
    ToolContent,
    convert_mcp_call_result,
    summarize_tool_content,
)
from harness.mcp.transports import SharedHTTPPool, build_fastmcp_client, build_transport

__all__ = [
    "ApprovalDecision",
    "ApprovalHandler",
    "ApprovalPredicate",
    "ApprovalRequest",
    "AuthResolver",
    "BaseStoreTokenStorage",
    "CircuitBreaker",
    "CircuitState",
    "ConnectionState",
    "ConvertedMCPResult",
    "CredentialProvider",
    "DiscoveredMCPTool",
    "HITLGate",
    "HITLGateResult",
    "HITLPolicy",
    "HITL_INTERRUPT_TYPE",
    "HealthMonitor",
    "HealthState",
    "MCPAccessController",
    "MCPAccessPolicy",
    "MCPAuthConfig",
    "MCPAuthError",
    "MCPAuthType",
    "MCPCacheMode",
    "MCPHITLMode",
    "MCPManager",
    "MCPProtocolMode",
    "MCPRetryConfig",
    "MCPServerConfig",
    "MCPServerConnection",
    "MCPServersFileConfig",
    "MCPToolFilterConfig",
    "MCPTransportType",
    "ORCHESTRATOR_DEFAULT_MCP_POLICY",
    "ResolvedAuth",
    "ServerHealthSnapshot",
    "SharedHTTPPool",
    "ToolCandidate",
    "ToolContent",
    "ToolSelector",
    "WORKER_DENY_ALL_MCP_POLICY",
    "apply_static_tool_filter",
    "build_fastmcp_client",
    "build_transport",
    "compute_call_fingerprint",
    "convert_mcp_call_result",
    "interpolate_env_template",
    "load_mcp_servers_from_json",
    "make_read_only_mcp_policy",
    "resolve_env_map",
    "summarize_tool_content",
]
