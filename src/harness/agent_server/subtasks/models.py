"""Pydantic v2 and domain models for Durable Async Sub-Agent Orchestration."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from harness.core.config import validate_safe_identifier

SubtaskStatus = Literal[
    "blocked",
    "pending",
    "running",
    "waiting",
    "success",
    "error",
    "cancelled",
]

TERMINAL_SUBTASK_STATUSES: frozenset[SubtaskStatus] = frozenset(
    {"success", "error", "cancelled"}
)
ACTIVE_SUBTASK_STATUSES: frozenset[SubtaskStatus] = frozenset(
    {"blocked", "pending", "running", "waiting"}
)

NON_RETRYABLE_ERROR_TYPES: tuple[type[BaseException], ...] = (
    PermissionError,
    ValueError,
    KeyError,
    TypeError,
)


class DAGCycleError(ValueError):
    """Raised when a batch of subtasks contains a cyclic or invalid `depends_on` graph."""


class SubtaskLeaseLostError(RuntimeError):
    """Raised when a stale worker's `(worker_id, fencing_token)` no longer owns a subtask."""


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso_or_none(dt: datetime | str | None) -> str | None:
    if dt is None:
        return None
    if isinstance(dt, str):
        return dt
    return dt.astimezone(UTC).isoformat()


def compute_subtask_idempotency_key(
    *,
    agent_type: str,
    input_data: dict[str, Any],
    tool_call_id: str | None = None,
    explicit_key: str | None = None,
) -> str:
    """Build a deterministic idempotency key so parent crash-replays never spawn duplicates."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    canonical = json.dumps(
        {
            "tool_call_id": tool_call_id or "",
            "agent_type": agent_type,
            "input": input_data,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
    prefix = tool_call_id.strip() if tool_call_id and tool_call_id.strip() else agent_type
    return f"{prefix}:{digest}"


@dataclass(frozen=True, slots=True)
class SubtaskRetryPolicy:
    """Exponential backoff + error-class retry policy preventing corrupt retries."""

    max_attempts: int = 3
    base_delay_s: float = 2.0
    max_delay_s: float = 60.0
    jitter_ratio: float = 0.2

    def is_retryable_exception(self, exc: BaseException) -> bool:
        """Return False for deterministic validation/permission errors that will never succeed on retry."""
        return not isinstance(exc, NON_RETRYABLE_ERROR_TYPES)

    def should_retry(
        self,
        *,
        attempt: int,
        max_attempts: int | None = None,
        retryable: bool = True,
    ) -> bool:
        cap = max_attempts if max_attempts is not None else self.max_attempts
        return bool(retryable) and attempt < cap

    def compute_backoff_seconds(self, attempt: int) -> float:
        """Compute bounded jittered exponential backoff delay for retry attempt `attempt` (1-indexed)."""
        exp = max(0, attempt - 1)
        delay = min(self.max_delay_s, self.base_delay_s * (2**exp))
        if self.jitter_ratio > 0.0:
            delay += delay * self.jitter_ratio * random.random()
        return round(min(self.max_delay_s, delay), 4)


class SubtaskSpecInput(BaseModel):
    """Declarative specification for one subtask to enqueue in a durable fan-out batch.

    `depends_on` may reference either sibling `idempotency_key` values within the same
    batch OR explicit existing `task_id` UUID strings.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    agent_type: str = Field(min_length=1)
    input: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = None
    batch_id: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    tool_call_id: str | None = None
    max_attempts: int | None = Field(default=None, ge=1, le=20)
    task_id: UUID | None = None

    @field_validator("agent_type")
    @classmethod
    def _validate_agent_type(cls, v: str) -> str:
        return validate_safe_identifier(v.strip(), "subtask.agent_type")

    def resolved_idempotency_key(self) -> str:
        return compute_subtask_idempotency_key(
            agent_type=self.agent_type,
            input_data=self.input,
            tool_call_id=self.tool_call_id,
            explicit_key=self.idempotency_key,
        )


@dataclass(slots=True)
class SubtaskRecord:
    """Durable Postgres/in-memory row representing an isolated sub-agent execution."""

    task_id: UUID
    parent_run_id: str
    parent_thread_id: str
    subtask_thread_id: str
    idempotency_key: str
    agent_type: str
    batch_id: str | None = None
    status: SubtaskStatus = "pending"
    depends_on: list[str] = field(default_factory=list)
    input: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    attempt: int = 0
    max_attempts: int = 3
    available_at: datetime = field(default_factory=utc_now)
    worker_id: str | None = None
    fencing_token: int = 0
    heartbeat_at: datetime | None = None
    lease_expires_at: datetime | None = None
    acked_at: datetime | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)

    @property
    def task_id_str(self) -> str:
        return str(self.task_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": str(self.task_id),
            "parent_run_id": self.parent_run_id,
            "parent_thread_id": self.parent_thread_id,
            "subtask_thread_id": self.subtask_thread_id,
            "idempotency_key": self.idempotency_key,
            "batch_id": self.batch_id,
            "agent_type": self.agent_type,
            "status": self.status,
            "depends_on": list(self.depends_on),
            "input": dict(self.input),
            "result": self.result,
            "error": self.error,
            "attempt": self.attempt,
            "max_attempts": self.max_attempts,
            "available_at": iso_or_none(self.available_at),
            "worker_id": self.worker_id,
            "fencing_token": self.fencing_token,
            "heartbeat_at": iso_or_none(self.heartbeat_at),
            "lease_expires_at": iso_or_none(self.lease_expires_at),
            "acked_at": iso_or_none(self.acked_at),
            "created_at": iso_or_none(self.created_at),
            "updated_at": iso_or_none(self.updated_at),
        }


class SubtaskResponse(BaseModel):
    """API response schema for inspecting durable subtasks of a run."""

    task_id: str
    parent_run_id: str
    parent_thread_id: str
    subtask_thread_id: str
    idempotency_key: str
    batch_id: str | None = None
    agent_type: str
    status: SubtaskStatus
    depends_on: list[str] = Field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    attempt: int = 0
    max_attempts: int = 3
    worker_id: str | None = None
    fencing_token: int = 0
    heartbeat_at: str | None = None
    lease_expires_at: str | None = None
    acked_at: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


def make_subtask_thread_id(task_id: UUID | None = None) -> tuple[UUID, str]:
    """Generate a `(task_id, subtask_thread_id)` pair isolated from the parent thread."""
    tid = task_id or uuid4()
    return tid, f"sub_{tid.hex}"
