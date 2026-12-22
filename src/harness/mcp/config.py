"""Pydantic v2 configuration models and JSON loader for MCP 2.0 servers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from harness.core.config import validate_safe_identifier
from harness.core.settings import ConfigurationError

MCPTransportType = Literal["streamable_http", "stdio", "sse", "in_memory"]
MCPProtocolMode = Literal["auto", "modern", "legacy"]
MCPAuthType = Literal[
    "none",
    "bearer",
    "api_key",
    "headers",
    "oauth2",
    "oauth2_client_credentials",
    "per_user",
]
MCPCacheMode = Literal["use", "refresh", "bypass"]
MCPHITLMode = Literal["never", "destructive", "non_readonly", "always"]


class MCPAuthConfig(BaseModel):
    """Authentication configuration for a single MCP server.

    Secrets are held in `SecretStr` or referenced by environment variable name so
    they are never exposed in logs, serialized snapshots, or error messages.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: MCPAuthType = "none"
    token: SecretStr | None = None
    token_env: str | None = None
    header_name: str = "X-Api-Key"
    headers: dict[str, str] = Field(default_factory=dict)
    secret_headers: dict[str, SecretStr] = Field(default_factory=dict)
    client_id: str | None = None
    client_id_env: str | None = None
    client_secret: SecretStr | None = None
    client_secret_env: str | None = None
    scopes: tuple[str, ...] = ()
    issuer: str | None = None
    token_endpoint_auth_method: Literal["client_secret_basic", "client_secret_post"] = (
        "client_secret_basic"
    )
    callback_port: int | None = None
    callback_host: str = "localhost"

    @model_validator(mode="after")
    def _validate_auth_fields(self) -> MCPAuthConfig:
        if self.type in ("bearer", "api_key"):
            if self.token is None and not (self.token_env and self.token_env.strip()):
                raise ConfigurationError(
                    f"MCPAuthConfig(type={self.type!r}) requires either `token` or `token_env`."
                )
        if self.type == "api_key" and not self.header_name.strip():
            raise ConfigurationError("MCPAuthConfig(type='api_key') requires a non-empty `header_name`.")
        if self.type == "oauth2_client_credentials":
            has_id = bool(self.client_id or (self.client_id_env and self.client_id_env.strip()))
            has_secret = bool(
                self.client_secret is not None
                or (self.client_secret_env and self.client_secret_env.strip())
            )
            if not (has_id and has_secret):
                raise ConfigurationError(
                    "MCPAuthConfig(type='oauth2_client_credentials') requires client_id/client_id_env "
                    "and client_secret/client_secret_env."
                )
        return self

    def redacted_summary(self) -> dict[str, Any]:
        """Return a safe, secret-free dictionary representation for diagnostics and APIs."""
        return {
            "type": self.type,
            "header_name": self.header_name if self.type == "api_key" else None,
            "token_env": self.token_env,
            "has_inline_token": self.token is not None,
            "header_keys": sorted({*self.headers.keys(), *self.secret_headers.keys()}),
            "scopes": list(self.scopes),
            "issuer": self.issuer,
        }


class MCPRetryConfig(BaseModel):
    """Retry and backoff settings for transient MCP transport failures.

    Only read-only or idempotent tools are retried automatically to prevent
    duplicate side effects on destructive or mutating operations.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_attempts: int = Field(default=3, ge=1, le=10)
    base_delay_s: float = Field(default=0.5, gt=0.0, le=30.0)
    max_delay_s: float = Field(default=8.0, gt=0.0, le=120.0)
    jitter_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    retry_non_idempotent: bool = False


class MCPToolFilterConfig(BaseModel):
    """Static discovery-time filter applied to tools advertised by one MCP server."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    include_tools: tuple[str, ...] = ()
    exclude_tools: tuple[str, ...] = ()
    read_only_only: bool = False
    exclude_destructive: bool = False
    max_tools: int | None = Field(default=None, ge=1, le=500)


class MCPServerConfig(BaseModel):
    """Complete declarative configuration for a single external or in-memory MCP server."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    name: str
    transport: MCPTransportType = "streamable_http"
    enabled: bool = True
    description: str = ""
    tags: tuple[str, ...] = ()

    # HTTP / SSE transport settings
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    max_sse_event_size: int = Field(default=4 * 1024 * 1024, ge=64 * 1024, le=64 * 1024 * 1024)
    verify_ssl: bool = True

    # Stdio transport settings
    command: str | None = None
    args: tuple[str, ...] = ()
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    keep_alive: bool = True

    # In-memory server target (FastMCP or mcp.server.mcpserver.MCPServer)
    in_memory_server: Any = Field(default=None, exclude=True)

    # MCP 2.0 protocol, caching, and resilience
    protocol_mode: MCPProtocolMode = "auto"
    enable_cache: bool = True
    cache_mode: MCPCacheMode = "use"
    connect_timeout_s: float | None = Field(default=None, gt=0.0, le=600.0)
    tool_timeout_s: float | None = Field(default=None, gt=0.0, le=3600.0)
    max_concurrent_calls: int | None = Field(default=None, ge=1, le=128)
    retry: MCPRetryConfig = Field(default_factory=MCPRetryConfig)

    # Auth, naming, filtering, and HITL overrides
    auth: MCPAuthConfig = Field(default_factory=MCPAuthConfig)
    tool_prefix: str | None = None
    tool_filter: MCPToolFilterConfig = Field(default_factory=MCPToolFilterConfig)
    hitl_mode: MCPHITLMode | None = None
    require_approval_tools: tuple[str, ...] = ()
    auto_approve_tools: tuple[str, ...] = ()

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        return validate_safe_identifier(v.strip(), "mcp.server.name")

    @field_validator("tool_prefix")
    @classmethod
    def _validate_prefix(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return validate_safe_identifier(v.strip(), "mcp.server.tool_prefix")

    @model_validator(mode="after")
    def _validate_transport_requirements(self) -> MCPServerConfig:
        if self.transport in ("streamable_http", "sse"):
            if not self.url or not self.url.strip():
                raise ConfigurationError(
                    f"MCP server {self.name!r} with transport {self.transport!r} requires a non-empty `url`."
                )
            parsed = urlsplit(self.url.strip())
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ConfigurationError(
                    f"MCP server {self.name!r} url {self.url!r} must be a valid http:// or https:// URL."
                )
        elif self.transport == "stdio":
            if not self.command or not self.command.strip():
                raise ConfigurationError(
                    f"MCP server {self.name!r} with transport 'stdio' requires a non-empty `command`."
                )
        elif self.transport == "in_memory":
            if self.in_memory_server is None:
                raise ConfigurationError(
                    f"MCP server {self.name!r} with transport 'in_memory' requires `in_memory_server`."
                )
        return self

    @property
    def effective_prefix(self) -> str:
        """Return the namespace prefix applied to discovered tools from this server."""
        return self.tool_prefix or self.name

    def redacted_dict(self) -> dict[str, Any]:
        """Return a safe, secret-free dictionary representation suitable for APIs and logs."""
        return {
            "name": self.name,
            "transport": self.transport,
            "enabled": self.enabled,
            "description": self.description,
            "tags": list(self.tags),
            "url": self.url,
            "command": self.command,
            "args": list(self.args),
            "cwd": self.cwd,
            "protocol_mode": self.protocol_mode,
            "enable_cache": self.enable_cache,
            "cache_mode": self.cache_mode,
            "connect_timeout_s": self.connect_timeout_s,
            "tool_timeout_s": self.tool_timeout_s,
            "max_concurrent_calls": self.max_concurrent_calls,
            "tool_prefix": self.effective_prefix,
            "hitl_mode": self.hitl_mode,
            "require_approval_tools": list(self.require_approval_tools),
            "auto_approve_tools": list(self.auto_approve_tools),
            "auth": self.auth.redacted_summary(),
            "tool_filter": self.tool_filter.model_dump(),
        }


class MCPServersFileConfig(BaseModel):
    """Schema for a declarative `mcp_servers.json` configuration file."""

    model_config = ConfigDict(extra="ignore")

    mcpServers: dict[str, dict[str, Any]] = Field(default_factory=dict)


def _coerce_server_entry(name: str, raw: dict[str, Any]) -> MCPServerConfig:
    """Convert a standard `mcpServers` JSON entry into a validated `MCPServerConfig`."""
    data = dict(raw)
    data.setdefault("name", name)

    if "transport" not in data:
        if data.get("url"):
            data["transport"] = "streamable_http"
        elif data.get("command"):
            data["transport"] = "stdio"
        else:
            raise ConfigurationError(
                f"MCP server {name!r} must specify `transport` (or `url` for HTTP / `command` for stdio)."
            )
    elif data["transport"] == "http":
        data["transport"] = "streamable_http"

    if isinstance(data.get("args"), list):
        data["args"] = tuple(str(a) for a in data["args"])
    if isinstance(data.get("tags"), list):
        data["tags"] = tuple(str(t) for t in data["tags"])
    if isinstance(data.get("require_approval_tools"), list):
        data["require_approval_tools"] = tuple(str(t) for t in data["require_approval_tools"])
    if isinstance(data.get("auto_approve_tools"), list):
        data["auto_approve_tools"] = tuple(str(t) for t in data["auto_approve_tools"])

    return MCPServerConfig.model_validate(data)


def load_mcp_servers_from_json(path: str | Path) -> list[MCPServerConfig]:
    """Load and validate MCP server definitions from a JSON file (`{"mcpServers": {...}}`)."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ConfigurationError(f"MCP config file not found: {cfg_path}")

    try:
        raw_payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"Invalid JSON in MCP config file {cfg_path}: {exc}") from exc

    if not isinstance(raw_payload, dict):
        raise ConfigurationError(
            f"MCP config file {cfg_path} must contain a JSON object at top level."
        )

    servers_map = raw_payload.get("mcpServers")
    if servers_map is None and "servers" in raw_payload:
        servers_map = raw_payload["servers"]
    if servers_map is None:
        return []
    if not isinstance(servers_map, dict):
        raise ConfigurationError(
            f"MCP config file {cfg_path} `mcpServers` field must be a JSON object."
        )

    configs: list[MCPServerConfig] = []
    for name, entry in servers_map.items():
        if not isinstance(entry, dict):
            raise ConfigurationError(
                f"MCP server entry {name!r} in {cfg_path} must be a JSON object."
            )
        configs.append(_coerce_server_entry(str(name), entry))
    return configs
