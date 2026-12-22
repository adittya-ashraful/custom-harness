"""Developer-controlled deployment settings, loaded once at startup and frozen.

Never populated from RunnableConfig, graph state, tool arguments, or model output.
"""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigurationError(ValueError):
    """Raised when deployment settings or per-run config fail validation."""


class BackendMismatchError(RuntimeError):
    """Raised when resuming a thread created under a different VFS backend."""


def _validate_postgres_uri(uri: str, field_name: str = "SUPABASE_DB_URI") -> str:
    """Validate Postgres connection URI syntax and reject unescaped '@' in credentials."""
    raw = uri.strip()
    if not raw:
        raise ConfigurationError(f"{field_name} cannot be empty when set.")
    if not (raw.startswith("postgresql://") or raw.startswith("postgres://")):
        raise ConfigurationError(f"{field_name} must start with 'postgresql://' or 'postgres://'.")
    parts = urlsplit(raw)
    if parts.netloc.count("@") > 1:
        raise ConfigurationError(
            f"{field_name} contains multiple '@' characters in netloc. "
            "URL-encode any '@' in the database password as '%40'."
        )
    if not parts.hostname:
        raise ConfigurationError(f"{field_name} is missing a valid hostname.")
    return raw


class Settings(BaseSettings):
    """Developer-controlled deployment settings, loaded once at startup and frozen.

    Never populated from RunnableConfig, graph state, tool arguments, or model output.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        frozen=True,
        extra="ignore",
        populate_by_name=True,
    )

    # VFS settings
    vfs_backend: Literal["memory"] = Field(
        default="memory",
        validation_alias="VFS_BACKEND",
    )

    # Parallelism & worker limits
    max_parallel_subagents: int = Field(
        default=4,
        ge=1,
        le=32,
        validation_alias="MAX_PARALLEL_SUBAGENTS",
    )
    worker_timeout_s: float = Field(
        default=180.0,
        gt=0.0,
        le=3600.0,
        validation_alias="WORKER_TIMEOUT_S",
    )
    worker_recursion_limit: int = Field(
        default=25,
        ge=2,
        le=200,
        validation_alias="WORKER_RECURSION_LIMIT",
    )
    orchestrator_recursion_limit: int = Field(
        default=50,
        ge=4,
        le=500,
        validation_alias="ORCHESTRATOR_RECURSION_LIMIT",
    )

    # Async background sub-agent limits
    max_concurrent_async_tasks: int = Field(
        default=4,
        ge=1,
        le=32,
        validation_alias="MAX_CONCURRENT_ASYNC_TASKS",
    )
    async_task_timeout_s: float = Field(
        default=1800.0,
        gt=0.0,
        le=86400.0,
        validation_alias="ASYNC_TASK_TIMEOUT_S",
    )
    async_update_strategy: Literal["interrupt", "enqueue"] = Field(
        default="interrupt",
        validation_alias="ASYNC_UPDATE_STRATEGY",
    )

    # Context management & summarization thresholds
    max_tool_output_chars: int = Field(
        default=60000,
        ge=500,
        le=500000,
        validation_alias="MAX_TOOL_OUTPUT_CHARS",
    )
    summary_trigger_tokens: int = Field(
        default=12000,
        ge=50,
        validation_alias="SUMMARY_TRIGGER_TOKENS",
    )
    summary_keep_messages: int = Field(
        default=8,
        ge=2,
        validation_alias="SUMMARY_KEEP_MESSAGES",
    )

    # Model identifiers (provider:model format for init_chat_model)
    orchestrator_model: str = Field(
        default="openai:gpt-4.1",
        min_length=3,
        validation_alias="ORCHESTRATOR_MODEL",
    )
    worker_model: str = Field(
        default="openai:gpt-4.1-mini",
        min_length=3,
        validation_alias="WORKER_MODEL",
    )
    summary_model: str = Field(
        default="openai:gpt-4.1-mini",
        min_length=3,
        validation_alias="SUMMARY_MODEL",
    )

    # Persistence & provider secrets
    supabase_db_uri: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("SUPABASE_DB_URI", "DATABASE_URL"),
    )
    db_pool_max_size: int = Field(
        default=10,
        ge=1,
        le=100,
        validation_alias="DB_POOL_MAX_SIZE",
    )
    memory_backend: Literal["auto", "postgres", "memory"] = Field(
        default="auto",
        validation_alias="MEMORY_BACKEND",
    )
    memory_embedding_model: str | None = Field(
        default="openai:text-embedding-3-small",
        validation_alias="MEMORY_EMBEDDING_MODEL",
    )
    memory_embedding_dims: int = Field(
        default=1536,
        ge=64,
        le=4096,
        validation_alias="MEMORY_EMBEDDING_DIMS",
    )
    memory_max_context_chars: int = Field(
        default=4000,
        ge=200,
        le=32000,
        validation_alias="MEMORY_MAX_CONTEXT_CHARS",
    )
    memory_max_items_per_scope: int = Field(
        default=100,
        ge=5,
        le=2000,
        validation_alias="MEMORY_MAX_ITEMS_PER_SCOPE",
    )
    memory_dedup_similarity_threshold: float = Field(
        default=0.85,
        gt=0.0,
        le=1.0,
        validation_alias="MEMORY_DEDUP_SIMILARITY_THRESHOLD",
    )
    memory_min_recall_score: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        validation_alias="MEMORY_MIN_RECALL_SCORE",
    )
    auto_extract_memories: bool = Field(
        default=False,
        validation_alias="AUTO_EXTRACT_MEMORIES",
    )
    openai_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="OPENAI_API_KEY",
    )
    deepseek_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="DEEPSEEK_API_KEY",
    )
    tavily_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="TAVILY_API_KEY",
    )
    worker_confine_to_work_dir: bool = Field(
        default=False,
        validation_alias="WORKER_CONFINE_TO_WORK_DIR",
    )

    # MCP 2.0 integration settings
    mcp_config_path: str | None = Field(
        default=None,
        validation_alias="MCP_CONFIG_PATH",
    )
    mcp_tool_timeout_s: float = Field(
        default=60.0,
        gt=0.0,
        le=3600.0,
        validation_alias="MCP_TOOL_TIMEOUT_S",
    )
    mcp_connect_timeout_s: float = Field(
        default=30.0,
        gt=0.0,
        le=600.0,
        validation_alias="MCP_CONNECT_TIMEOUT_S",
    )
    mcp_health_check_interval_s: float = Field(
        default=60.0,
        ge=0.0,
        le=86400.0,
        validation_alias="MCP_HEALTH_CHECK_INTERVAL_S",
    )
    mcp_circuit_failure_threshold: int = Field(
        default=3,
        ge=1,
        le=100,
        validation_alias="MCP_CIRCUIT_FAILURE_THRESHOLD",
    )
    mcp_circuit_recovery_timeout_s: float = Field(
        default=30.0,
        gt=0.0,
        le=3600.0,
        validation_alias="MCP_CIRCUIT_RECOVERY_TIMEOUT_S",
    )
    mcp_hitl_default_mode: Literal["never", "destructive", "non_readonly", "always"] = Field(
        default="destructive",
        validation_alias="MCP_HITL_DEFAULT_MODE",
    )
    mcp_max_tools_per_turn: int | None = Field(
        default=24,
        ge=1,
        le=256,
        validation_alias="MCP_MAX_TOOLS_PER_TURN",
    )
    mcp_max_concurrent_calls_per_server: int = Field(
        default=8,
        ge=1,
        le=128,
        validation_alias="MCP_MAX_CONCURRENT_CALLS_PER_SERVER",
    )
    mcp_max_inline_bytes: int = Field(
        default=2 * 1024 * 1024,
        ge=1024,
        le=50 * 1024 * 1024,
        validation_alias="MCP_MAX_INLINE_BYTES",
    )
    mcp_multimodal_enabled: bool = Field(
        default=True,
        validation_alias="MCP_MULTIMODAL_ENABLED",
    )
    mcp_tool_name_separator: Literal["_", "__"] = Field(
        default="_",
        validation_alias="MCP_TOOL_NAME_SEPARATOR",
    )
    mcp_fail_fast: bool = Field(
        default=False,
        validation_alias="MCP_FAIL_FAST",
    )
    mcp_allow_http_stdio: bool = Field(
        default=False,
        validation_alias="MCP_ALLOW_HTTP_STDIO",
    )
    mcp_allow_private_urls: bool = Field(
        default=False,
        validation_alias="MCP_ALLOW_PRIVATE_URLS",
    )
    mcp_allowed_env_prefixes: str = Field(
        default="MCP_",
        validation_alias="MCP_ALLOWED_ENV_PREFIXES",
    )
    mcp_token_encryption_key: SecretStr | None = Field(
        default=None,
        validation_alias="MCP_TOKEN_ENCRYPTION_KEY",
    )
    mcp_headless: bool = Field(
        default=True,
        validation_alias="MCP_HEADLESS",
    )

    # API Server authentication, CORS, and rate limiting
    harness_auth_mode: Literal["auto", "api_key", "disabled"] = Field(
        default="auto",
        validation_alias="HARNESS_AUTH_MODE",
    )
    harness_api_keys: SecretStr | None = Field(
        default=None,
        validation_alias="HARNESS_API_KEYS",
    )
    harness_admin_api_keys: SecretStr | None = Field(
        default=None,
        validation_alias="HARNESS_ADMIN_API_KEYS",
    )
    cors_allowed_origins: str = Field(
        default="",
        validation_alias="CORS_ALLOWED_ORIGINS",
    )
    rate_limit_rpm: int = Field(
        default=0,
        ge=0,
        le=100000,
        validation_alias="RATE_LIMIT_RPM",
    )

    # Distributed Agent Server & Queue Worker settings
    agent_server_backend: Literal["auto", "postgres_redis", "memory"] = Field(
        default="auto",
        validation_alias="AGENT_SERVER_BACKEND",
    )
    redis_url: SecretStr | None = Field(
        default=None,
        validation_alias="REDIS_URL",
    )
    n_jobs_per_worker: int = Field(
        default=10,
        ge=1,
        le=256,
        validation_alias="N_JOBS_PER_WORKER",
    )
    queue_lease_ttl_s: float = Field(
        default=30.0,
        ge=1.0,
        le=3600.0,
        validation_alias="QUEUE_LEASE_TTL_S",
    )
    queue_poll_interval_s: float = Field(
        default=2.0,
        gt=0.0,
        le=60.0,
        validation_alias="QUEUE_POLL_INTERVAL_S",
    )
    resumable_stream_ttl_seconds: int = Field(
        default=120,
        ge=5,
        le=86400,
        validation_alias="RESUMABLE_STREAM_TTL_SECONDS",
    )
    worker_shutdown_grace_s: float = Field(
        default=30.0,
        ge=1.0,
        le=600.0,
        validation_alias="WORKER_SHUTDOWN_GRACE_S",
    )
    worker_heartbeat_interval_s: float = Field(
        default=10.0,
        ge=0.5,
        le=300.0,
        validation_alias="WORKER_HEARTBEAT_INTERVAL_S",
    )
    worker_stale_heartbeat_s: float = Field(
        default=45.0,
        ge=2.0,
        le=600.0,
        validation_alias="WORKER_STALE_HEARTBEAT_S",
    )
    default_durability: Literal["async", "sync", "exit"] = Field(
        default="async",
        validation_alias="DEFAULT_DURABILITY",
    )
    sse_keepalive_s: float = Field(
        default=15.0,
        ge=1.0,
        le=300.0,
        validation_alias="SSE_KEEPALIVE_S",
    )
    run_timeout_s: float | None = Field(
        default=None,
        gt=0.0,
        le=86400.0,
        validation_alias="RUN_TIMEOUT_S",
    )
    run_retry_base_delay_s: float = Field(
        default=2.0,
        ge=0.0,
        le=300.0,
        validation_alias="RUN_RETRY_BASE_DELAY_S",
    )
    cron_poll_interval_s: float = Field(
        default=15.0,
        ge=0.5,
        le=3600.0,
        validation_alias="CRON_POLL_INTERVAL_S",
    )
    webhook_timeout_s: float = Field(
        default=10.0,
        gt=0.0,
        le=120.0,
        validation_alias="WEBHOOK_TIMEOUT_S",
    )
    log_json: bool = Field(
        default=False,
        validation_alias="HARNESS_LOG_JSON",
    )

    # Durable Async Sub-Agent Orchestration settings
    max_subagents_per_run: int = Field(
        default=5,
        ge=1,
        le=128,
        validation_alias="MAX_SUBAGENTS_PER_RUN",
    )
    subtask_lease_ttl_s: float = Field(
        default=30.0,
        ge=1.0,
        le=3600.0,
        validation_alias="SUBTASK_LEASE_TTL_S",
    )
    subtask_heartbeat_interval_s: float = Field(
        default=10.0,
        ge=0.2,
        le=300.0,
        validation_alias="SUBTASK_HEARTBEAT_INTERVAL_S",
    )
    subtask_recovery_interval_s: float = Field(
        default=5.0,
        ge=0.1,
        le=300.0,
        validation_alias="SUBTASK_RECOVERY_INTERVAL_S",
    )
    subtask_max_attempts: int = Field(
        default=3,
        ge=1,
        le=20,
        validation_alias="SUBTASK_MAX_ATTEMPTS",
    )
    subtask_retry_base_delay_s: float = Field(
        default=2.0,
        gt=0.0,
        le=300.0,
        validation_alias="SUBTASK_RETRY_BASE_DELAY_S",
    )
    subtask_retry_max_delay_s: float = Field(
        default=60.0,
        gt=0.0,
        le=3600.0,
        validation_alias="SUBTASK_RETRY_MAX_DELAY_S",
    )

    @field_validator("supabase_db_uri")
    @classmethod
    def _check_supabase_uri(cls, v: SecretStr | None) -> SecretStr | None:
        if v is None:
            return None
        _validate_postgres_uri(v.get_secret_value(), "SUPABASE_DB_URI")
        return v

    def require_db_uri(self) -> str:
        """Return the validated Postgres URI or raise ConfigurationError."""
        if self.supabase_db_uri is None:
            raise ConfigurationError(
                "SUPABASE_DB_URI is not configured. Set SUPABASE_DB_URI in the environment or .env."
            )
        return _validate_postgres_uri(self.supabase_db_uri.get_secret_value(), "SUPABASE_DB_URI")
