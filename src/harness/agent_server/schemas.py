"""Pydantic v2 request and response schemas for the AgentServer API plane."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from harness.agent_server.queue.models import (
    DurabilityMode,
    MultitaskStrategy,
    OnDisconnectMode,
    RunStatus,
    ThreadStatus,
)
from harness.mcp.access import MCPAccessPolicy
from harness.mcp.config import (
    MCPAuthConfig,
    MCPCacheMode,
    MCPHITLMode,
    MCPProtocolMode,
    MCPRetryConfig,
    MCPServerConfig,
    MCPToolFilterConfig,
)


# ---------------------------------------------------------------------------
# Thread & Run API Schemas
# ---------------------------------------------------------------------------


class ThreadCreateRequest(BaseModel):
    """Payload to create a new persistent thread."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str | None = None
    user_id: str = "default_user"
    metadata: dict[str, Any] = Field(default_factory=dict)
    if_exists: Literal["raise", "do_nothing"] = "raise"


class ThreadResponse(BaseModel):
    """Persistent thread metadata and current lifecycle status."""

    thread_id: str
    user_id: str
    status: ThreadStatus
    metadata: dict[str, Any] = Field(default_factory=dict)
    last_fencing_token: int = 0
    created_at: str | None = None
    updated_at: str | None = None


class ThreadSearchRequest(BaseModel):
    """Filter criteria for `POST /api/v1/threads/search`."""

    model_config = ConfigDict(extra="forbid")

    user_id: str | None = None
    status: ThreadStatus | None = None
    metadata: dict[str, Any] | None = None
    limit: int = Field(default=50, ge=1, le=200)


class ThreadStateUpdateRequest(BaseModel):
    """Payload to update or branch thread checkpoint state (`POST /api/v1/threads/{id}/state`)."""

    model_config = ConfigDict(extra="forbid")

    values: dict[str, Any] = Field(default_factory=dict)
    as_node: str | None = None
    checkpoint_id: str | None = None
    user_id: str = "default_user"


class ThreadStateResponse(BaseModel):
    """Read-only checkpoint state snapshot returned directly by the API server."""

    thread_id: str
    user_id: str
    status: ThreadStatus
    checkpoint_id: str | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    files: dict[str, str] = Field(default_factory=dict)
    todo_counts: dict[str, int] | None = None
    summary: str = ""
    async_tasks: dict[str, Any] = Field(default_factory=dict)
    interrupts: list[Any] = Field(default_factory=list)


class RunCommandInput(BaseModel):
    """LangGraph Command payload for resuming an interrupted run or updating state."""

    model_config = ConfigDict(extra="forbid")

    resume: Any = None
    update: dict[str, Any] | None = None
    goto: str | None = None


class RunCreateRequest(BaseModel):
    """Payload to enqueue a new agent run (or resume an interrupted thread)."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = "default_user"
    graph_id: str = "orchestrator"
    input: dict[str, Any] | None = None
    message: str | None = None
    initial_files: dict[str, str] | None = None
    command: RunCommandInput | None = None
    stream_mode: list[str] | str = Field(default_factory=lambda: ["updates", "custom"])
    durability: DurabilityMode | None = None
    multitask_strategy: MultitaskStrategy = "enqueue"
    if_not_exists: Literal["create", "reject"] = "create"
    on_disconnect: OnDisconnectMode = "continue"
    after_seconds: float = Field(default=0.0, ge=0.0, le=86400.0)
    recursion_limit: int | None = Field(default=None, ge=5, le=500)
    timeout_s: float | None = Field(default=None, ge=1.0, le=86400.0)
    webhook_url: str | None = None
    idempotency_key: str | None = None
    strict_resume: bool = True

    @model_validator(mode="after")
    def _validate_input_or_command(self) -> RunCreateRequest:
        if self.input is None and self.message is None and self.command is None:
            raise ValueError("Provide at least one of `message`, `input`, or `command`.")
        return self

    def normalized_input(self) -> dict[str, Any] | None:
        if self.input is not None:
            data = dict(self.input)
            if self.initial_files and "initial_files" not in data:
                data["initial_files"] = dict(self.initial_files)
            return data
        if self.message is not None:
            data = {"message": self.message}
            if self.initial_files:
                data["initial_files"] = dict(self.initial_files)
            return data
        return None

    def normalized_command(self) -> dict[str, Any] | None:
        if self.command is None:
            return None
        dumped = self.command.model_dump(exclude_none=True)
        # Preserve explicit `resume=None` only if caller intentionally passed it via fields_set
        if "resume" in self.command.model_fields_set and "resume" not in dumped:
            dumped["resume"] = self.command.resume
        return dumped or None


class RunResumeRequest(BaseModel):
    """Dedicated payload for resuming an interrupted run (`POST .../runs/{run_id}/resume`)."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = "default_user"
    resume: Any
    update: dict[str, Any] | None = None
    stream_mode: list[str] | str = Field(default_factory=lambda: ["updates", "custom"])
    durability: DurabilityMode | None = None
    multitask_strategy: MultitaskStrategy = "enqueue"
    on_disconnect: OnDisconnectMode = "continue"
    recursion_limit: int | None = Field(default=None, ge=5, le=500)
    strict_resume: bool = True


class RunResponse(BaseModel):
    """Durable run metadata, ownership, status, result, and interrupts."""

    run_id: str
    thread_id: str
    user_id: str
    graph_id: str
    status: RunStatus
    multitask_strategy: MultitaskStrategy
    durability: DurabilityMode
    parent_run_id: str | None = None
    resumed_from_run_id: str | None = None
    attempt: int = 0
    max_attempts: int = 3
    worker_id: str | None = None
    lease_owner: str | None = None
    fencing_token: int = 0
    result: dict[str, Any] | None = None
    interrupts: list[Any] | None = None
    error: str | None = None
    webhook_url: str | None = None
    idempotency_key: str | None = None
    created_at: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str | None = None


class AssistantCreateRequest(BaseModel):
    """Payload to register or update a named assistant (`graph_id`) configuration."""

    model_config = ConfigDict(extra="forbid")

    graph_id: str
    name: str = ""
    description: str = ""
    system_prompt: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AssistantResponse(BaseModel):
    """Registered assistant (`graph_id`) descriptor."""

    graph_id: str
    name: str
    description: str = ""
    system_prompt: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    builtin: bool = False


class CronCreateRequest(BaseModel):
    """Payload to schedule a recurring background agent run."""

    model_config = ConfigDict(extra="forbid")

    schedule: str
    user_id: str = "default_user"
    thread_id: str | None = None
    graph_id: str = "orchestrator"
    message: str | None = None
    input: dict[str, Any] | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    webhook_url: str | None = None

    @model_validator(mode="after")
    def _validate_payload(self) -> CronCreateRequest:
        if self.input is None and self.message is None:
            raise ValueError("Provide either `message` or `input` for cron schedule.")
        return self

    def normalized_input(self) -> dict[str, Any]:
        if self.input is not None:
            return dict(self.input)
        return {"message": str(self.message or "")}


class CronResponse(BaseModel):
    """Durable recurring cron schedule metadata."""

    cron_id: str
    thread_id: str | None = None
    user_id: str
    graph_id: str
    schedule: str
    input: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    webhook_url: str | None = None
    enabled: bool = True
    last_run_at: str | None = None
    next_run_at: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


# ---------------------------------------------------------------------------
# MCP Runtime Management Schemas (existing, preserved)
# ---------------------------------------------------------------------------


class MCPServerCreateRequest(BaseModel):
    """Payload to register and connect an MCP server at runtime via HTTP API."""

    model_config = ConfigDict(extra="forbid")

    name: str
    transport: Literal["streamable_http", "stdio", "sse"] = "streamable_http"
    enabled: bool = True
    description: str = ""
    tags: list[str] = Field(default_factory=list)

    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    max_sse_event_size: int = 4 * 1024 * 1024
    verify_ssl: bool = True

    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    keep_alive: bool = True

    protocol_mode: MCPProtocolMode = "auto"
    enable_cache: bool = True
    cache_mode: MCPCacheMode = "use"
    connect_timeout_s: float | None = None
    tool_timeout_s: float | None = None
    max_concurrent_calls: int | None = None
    retry: MCPRetryConfig = Field(default_factory=MCPRetryConfig)
    auth: MCPAuthConfig = Field(default_factory=MCPAuthConfig)
    tool_prefix: str | None = None
    tool_filter: MCPToolFilterConfig = Field(default_factory=MCPToolFilterConfig)
    hitl_mode: MCPHITLMode | None = None
    require_approval_tools: list[str] = Field(default_factory=list)
    auto_approve_tools: list[str] = Field(default_factory=list)

    connect: bool = True
    replace: bool = False

    def to_server_config(self) -> MCPServerConfig:
        """Validate and convert into an immutable `MCPServerConfig`."""
        return MCPServerConfig(
            name=self.name,
            transport=self.transport,
            enabled=self.enabled,
            description=self.description,
            tags=tuple(self.tags),
            url=self.url,
            headers=dict(self.headers),
            max_sse_event_size=self.max_sse_event_size,
            verify_ssl=self.verify_ssl,
            command=self.command,
            args=tuple(self.args),
            env=dict(self.env),
            cwd=self.cwd,
            keep_alive=self.keep_alive,
            protocol_mode=self.protocol_mode,
            enable_cache=self.enable_cache,
            cache_mode=self.cache_mode,
            connect_timeout_s=self.connect_timeout_s,
            tool_timeout_s=self.tool_timeout_s,
            max_concurrent_calls=self.max_concurrent_calls,
            retry=self.retry,
            auth=self.auth,
            tool_prefix=self.tool_prefix,
            tool_filter=self.tool_filter,
            hitl_mode=self.hitl_mode,
            require_approval_tools=tuple(self.require_approval_tools),
            auto_approve_tools=tuple(self.auto_approve_tools),
        )


class MCPRefreshRequest(BaseModel):
    """Payload to force tool discovery refresh on one or all MCP servers."""

    model_config = ConfigDict(extra="forbid")

    cache_mode: MCPCacheMode = "refresh"


class MCPAgentPolicyRequest(BaseModel):
    """Payload to configure a per-agent `MCPAccessPolicy` at runtime."""

    model_config = ConfigDict(extra="forbid")

    allowed_servers: list[str] | Literal["*"] = Field(default_factory=list)
    denied_servers: list[str] = Field(default_factory=list)
    allowed_tools: list[str] | Literal["*"] = "*"
    denied_tools: list[str] = Field(default_factory=list)
    read_only_only: bool = False
    allow_destructive: bool = False

    def to_policy(self) -> MCPAccessPolicy:
        return MCPAccessPolicy(
            allowed_servers="*" if self.allowed_servers == "*" else tuple(self.allowed_servers),
            denied_servers=tuple(self.denied_servers),
            allowed_tools="*" if self.allowed_tools == "*" else tuple(self.allowed_tools),
            denied_tools=tuple(self.denied_tools),
            read_only_only=self.read_only_only,
            allow_destructive=self.allow_destructive,
        )


class MCPServerStatusResponse(BaseModel):
    """Redacted server config, health snapshot, and discovered tool list."""

    config: dict[str, Any]
    health: dict[str, Any]
    tools: list[str]


class MCPToolSummary(BaseModel):
    """Summary metadata for a dynamically registered MCP tool."""

    name: str
    server_name: str
    upstream_name: str | None = None
    description: str = ""
    annotations: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
