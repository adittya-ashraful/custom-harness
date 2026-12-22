"""Caller-controlled per-run configuration validation.

Strictly limited to thread_id and user_id from RunnableConfig.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig

from harness.core.settings import ConfigurationError

logger = logging.getLogger(__name__)

# Strict allow-list pattern for storage namespaces and identifiers:
# Starts with alphanumeric, followed by up to 63 alphanumeric, underscore, or hyphen chars.
# Explicitly prevents empty values, '.', '..', slashes, backslashes, NULs, and over-long strings.
SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
MAX_ID_LENGTH = 64

ALLOWED_CONFIGURABLE_KEYS = frozenset({"thread_id", "user_id"})

# Internal keys injected by LangGraph's Pregel runtime into config["configurable"]
_LANGGRAPH_INTERNAL_PREFIXES = (
    "__pregel",
    "checkpoint_",
    "langgraph_",
)


def validate_safe_identifier(value: Any, field_name: str) -> str:
    """Validate thread_id or user_id against path traversal and length."""
    if not isinstance(value, str):
        raise ConfigurationError(
            f"Invalid {field_name}: expected a non-empty string, got {type(value).__name__}."
        )
    if not value:
        raise ConfigurationError(f"Invalid {field_name}: value cannot be empty.")
    if len(value) > MAX_ID_LENGTH:
        raise ConfigurationError(
            f"Invalid {field_name}: length {len(value)} exceeds max limit of {MAX_ID_LENGTH}."
        )
    if ".." in value or "/" in value or "\\" in value or "\x00" in value:
        raise ConfigurationError(
            f"Invalid {field_name} {value!r}: path separators and '..' are forbidden."
        )
    if not SAFE_ID_PATTERN.match(value):
        raise ConfigurationError(
            f"Invalid {field_name} {value!r}: must match {SAFE_ID_PATTERN.pattern}."
        )
    return value


@dataclass(frozen=True, slots=True)
class RunContext:
    """Validated per-run identity extracted from RunnableConfig."""

    thread_id: str
    user_id: str
    ignored_keys: tuple[str, ...] = ()

    @property
    def user_memory_namespace(self) -> tuple[str, str, str]:
        """Return the BaseStore namespace for user-scoped long-term memory."""
        return ("memory", "user", self.user_id)

    def agent_memory_namespace(self, agent_name: str = "orchestrator") -> tuple[str, str, str, str]:
        """Return the BaseStore namespace for user-isolated agent-scoped long-term memory."""
        clean_agent = validate_safe_identifier(agent_name, "agent_name")
        return ("memory", "agent", self.user_id, clean_agent)


def extract_run_context(config: RunnableConfig | dict[str, Any] | None) -> RunContext:
    """Validate and extract RunContext from RunnableConfig['configurable'].

    Ignores and logs a warning for any caller-supplied keys outside
    {thread_id, user_id} (such as vfs_backend).
    """
    configurable: dict[str, Any] = {}
    if isinstance(config, dict):
        raw_cfg = config.get("configurable")
        if isinstance(raw_cfg, dict):
            configurable = raw_cfg

    ignored: list[str] = []
    for key in configurable:
        if key in ALLOWED_CONFIGURABLE_KEYS:
            continue
        if key.startswith(_LANGGRAPH_INTERNAL_PREFIXES):
            continue
        ignored.append(key)
        logger.warning(
            "Ignoring unsupported per-run configurable key %r; only %s are permitted.",
            key,
            sorted(ALLOWED_CONFIGURABLE_KEYS),
        )

    thread_id = validate_safe_identifier(configurable.get("thread_id"), "thread_id")
    user_id = validate_safe_identifier(configurable.get("user_id", "default_user"), "user_id")

    return RunContext(
        thread_id=thread_id,
        user_id=user_id,
        ignored_keys=tuple(sorted(ignored)),
    )


FORBIDDEN_WORKER_TOOLS: frozenset[str] = frozenset(
    {
        "delete_file",
        "write_todos",
        "task",
        "start_async_task",
        "check_async_task",
        "update_async_task",
        "cancel_async_task",
        "list_async_tasks",
        "update_memory",
        "delete_memory",
        "consolidate_memories",
        "list_mcp_servers",
        "check_mcp_health",
        "refresh_mcp_tools",
    }
)
