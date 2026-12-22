"""Domain models and exceptions for the durable AgentServer task queue and lease system."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

ThreadStatus = Literal["idle", "busy", "waiting", "interrupted", "error"]
RunStatus = Literal[
    "pending",
    "running",
    "waiting_for_subtasks",
    "success",
    "error",
    "interrupted",
    "cancelled",
    "timeout",
]
DurabilityMode = Literal["async", "sync", "exit"]
MultitaskStrategy = Literal["enqueue", "reject", "interrupt", "rollback"]
OnDisconnectMode = Literal["continue", "cancel"]

TERMINAL_RUN_STATUSES: frozenset[RunStatus] = frozenset(
    {"success", "error", "interrupted", "cancelled", "timeout"}
)


class QueueConflictError(RuntimeError):
    """Raised when a run creation or resume conflicts with thread/run state (HTTP 409)."""


class LeaseLostError(RuntimeError):
    """Raised when a stale worker's `(worker_id, fencing_token)` no longer owns the run lease."""


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso_or_none(dt: datetime | str | None) -> str | None:
    if dt is None:
        return None
    if isinstance(dt, str):
        return dt
    return dt.astimezone(UTC).isoformat()


@dataclass(slots=True)
class ThreadRecord:
    """Persistent thread row tracking status and monotonic fencing token counter."""

    thread_id: str
    user_id: str
    status: ThreadStatus = "idle"
    metadata: dict[str, Any] = field(default_factory=dict)
    last_fencing_token: int = 0
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "user_id": self.user_id,
            "status": self.status,
            "metadata": dict(self.metadata),
            "last_fencing_token": self.last_fencing_token,
            "created_at": iso_or_none(self.created_at),
            "updated_at": iso_or_none(self.updated_at),
        }


@dataclass(slots=True)
class RunRecord:
    """Durable queued/running/completed agent execution record with fencing ownership."""

    run_id: str
    thread_id: str
    user_id: str
    graph_id: str = "orchestrator"
    status: RunStatus = "pending"
    input: dict[str, Any] | None = None
    command: dict[str, Any] | None = None
    config: dict[str, Any] = field(default_factory=dict)
    multitask_strategy: MultitaskStrategy = "enqueue"
    durability: DurabilityMode = "async"
    parent_run_id: str | None = None
    resumed_from_run_id: str | None = None
    attempt: int = 0
    max_attempts: int = 3
    available_at: datetime = field(default_factory=utc_now)
    worker_id: str | None = None
    lease_owner: str | None = None
    fencing_token: int = 0
    lease_expires_at: datetime | None = None
    result: dict[str, Any] | None = None
    interrupts: list[Any] | None = None
    error: str | None = None
    cancel_requested: bool = False
    webhook_url: str | None = None
    idempotency_key: str | None = None
    created_at: datetime = field(default_factory=utc_now)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    updated_at: datetime = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "thread_id": self.thread_id,
            "user_id": self.user_id,
            "graph_id": self.graph_id,
            "status": self.status,
            "input": self.input,
            "command": self.command,
            "config": dict(self.config),
            "multitask_strategy": self.multitask_strategy,
            "durability": self.durability,
            "parent_run_id": self.parent_run_id,
            "resumed_from_run_id": self.resumed_from_run_id,
            "attempt": self.attempt,
            "max_attempts": self.max_attempts,
            "available_at": iso_or_none(self.available_at),
            "worker_id": self.worker_id,
            "lease_owner": self.lease_owner,
            "fencing_token": self.fencing_token,
            "lease_expires_at": iso_or_none(self.lease_expires_at),
            "result": self.result,
            "interrupts": self.interrupts,
            "error": self.error,
            "cancel_requested": self.cancel_requested,
            "webhook_url": self.webhook_url,
            "idempotency_key": self.idempotency_key,
            "created_at": iso_or_none(self.created_at),
            "started_at": iso_or_none(self.started_at),
            "completed_at": iso_or_none(self.completed_at),
            "updated_at": iso_or_none(self.updated_at),
        }


@dataclass(slots=True)
class LeaseRecord:
    """Exclusive per-thread execution lease paired with a monotonic `fencing_token`."""

    thread_id: str
    run_id: str
    worker_id: str
    fencing_token: int
    acquired_at: datetime = field(default_factory=utc_now)
    expires_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class WorkerHeartbeat:
    """Live worker registration and concurrency telemetry."""

    worker_id: str
    hostname: str
    max_jobs: int
    active_jobs: int = 0
    started_at: datetime = field(default_factory=utc_now)
    last_heartbeat_at: datetime = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "hostname": self.hostname,
            "max_jobs": self.max_jobs,
            "active_jobs": self.active_jobs,
            "started_at": iso_or_none(self.started_at),
            "last_heartbeat_at": iso_or_none(self.last_heartbeat_at),
        }


@dataclass(slots=True)
class CronRecord:
    """Durable recurring cron schedule triggering background agent runs."""

    cron_id: str
    schedule: str
    user_id: str = "default_user"
    thread_id: str | None = None
    graph_id: str = "orchestrator"
    input: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    webhook_url: str | None = None
    enabled: bool = True
    last_run_at: datetime | None = None
    next_run_at: datetime = field(default_factory=utc_now)
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cron_id": self.cron_id,
            "thread_id": self.thread_id,
            "user_id": self.user_id,
            "graph_id": self.graph_id,
            "schedule": self.schedule,
            "input": dict(self.input),
            "config": dict(self.config),
            "webhook_url": self.webhook_url,
            "enabled": self.enabled,
            "last_run_at": iso_or_none(self.last_run_at),
            "next_run_at": iso_or_none(self.next_run_at),
            "created_at": iso_or_none(self.created_at),
            "updated_at": iso_or_none(self.updated_at),
        }
