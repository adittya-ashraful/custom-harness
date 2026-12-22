"""Abstract `QueueStore` protocol for durable runs, per-thread leases, and worker heartbeats."""

from __future__ import annotations

from typing import Any, Protocol

from harness.agent_server.queue.models import (
    CronRecord,
    DurabilityMode,
    MultitaskStrategy,
    RunRecord,
    RunStatus,
    ThreadRecord,
    WorkerHeartbeat,
)


class QueueStore(Protocol):
    """Durable storage interface shared by API Servers and Queue Workers."""

    async def setup(self) -> None:
        """Create tables/indexes idempotently if needed."""
        ...

    async def create_thread(
        self,
        *,
        thread_id: str | None = None,
        user_id: str = "default_user",
        metadata: dict[str, Any] | None = None,
        if_exists: str = "raise",
    ) -> ThreadRecord:
        ...

    async def get_thread(self, thread_id: str) -> ThreadRecord | None:
        ...

    async def list_threads(
        self,
        *,
        user_id: str | None = None,
        limit: int = 50,
    ) -> list[ThreadRecord]:
        ...

    async def search_threads(
        self,
        *,
        user_id: str | None = None,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
        limit: int = 50,
    ) -> list[ThreadRecord]:
        ...

    async def delete_thread(self, thread_id: str) -> bool:
        ...

    async def create_run(
        self,
        *,
        thread_id: str,
        user_id: str = "default_user",
        graph_id: str = "orchestrator",
        input_data: dict[str, Any] | None = None,
        command: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        multitask_strategy: MultitaskStrategy = "enqueue",
        durability: DurabilityMode = "async",
        if_not_exists: str = "create",
        after_seconds: float = 0.0,
        max_attempts: int = 3,
        resumed_from_run_id: str | None = None,
        strict_resume: bool = True,
        webhook_url: str | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[RunRecord, list[str]]:
        """Insert a `pending` run. Returns `(run_record, run_ids_to_cancel)`."""
        ...

    async def get_run(self, run_id: str, *, thread_id: str | None = None) -> RunRecord | None:
        ...

    async def list_runs(
        self,
        thread_id: str,
        *,
        limit: int = 50,
    ) -> list[RunRecord]:
        ...

    async def claim_next_run(
        self,
        *,
        worker_id: str,
        lease_ttl_s: float = 30.0,
    ) -> RunRecord | None:
        """Reclaim stale leases and atomically claim the next eligible run with a fresh fencing token."""
        ...

    async def renew_lease(
        self,
        *,
        run_id: str,
        thread_id: str,
        worker_id: str,
        fencing_token: int,
        lease_ttl_s: float = 30.0,
    ) -> bool:
        """Extend the lease ONLY if `(worker_id, fencing_token)` still owns it."""
        ...

    async def finish_run(
        self,
        *,
        run_id: str,
        thread_id: str,
        worker_id: str,
        fencing_token: int,
        status: RunStatus,
        result: dict[str, Any] | None = None,
        interrupts: list[Any] | None = None,
        error: str | None = None,
    ) -> RunRecord:
        """Transition a running run to a terminal status and release its lease with fencing validation."""
        ...

    async def retry_run(
        self,
        *,
        run_id: str,
        thread_id: str,
        worker_id: str,
        fencing_token: int,
        error: str,
        delay_s: float = 2.0,
    ) -> RunRecord:
        """Requeue a running run with exponential backoff after a transient failure."""
        ...

    async def park_run_for_subtasks(
        self,
        *,
        run_id: str,
        thread_id: str,
        worker_id: str,
        fencing_token: int,
    ) -> RunRecord:
        """Park a running parent run into `waiting_for_subtasks` and release its thread lease."""
        ...

    async def requeue_waiting_parent(
        self,
        *,
        run_id: str,
        command: dict[str, Any],
    ) -> RunRecord | None:
        """Atomically transition `waiting_for_subtasks -> pending` once with resume `command`."""
        ...

    async def release_lease(
        self,
        *,
        thread_id: str,
        run_id: str,
        worker_id: str,
        fencing_token: int,
        requeue_if_running: bool = False,
    ) -> bool:
        """Release lease ONLY if `(worker_id, fencing_token)` still owns it."""
        ...

    async def request_cancel(
        self,
        *,
        run_id: str,
        thread_id: str | None = None,
    ) -> tuple[RunRecord, bool]:
        """Cancel a pending run directly or signal a running run for worker cancellation.

        Returns `(run_record, needs_worker_signal)`.
        """
        ...

    async def heartbeat_worker(
        self,
        *,
        worker_id: str,
        hostname: str,
        max_jobs: int,
        active_jobs: int,
    ) -> WorkerHeartbeat:
        ...

    async def remove_worker(self, worker_id: str) -> None:
        ...

    async def list_active_workers(self, *, stale_after_s: float = 45.0) -> list[WorkerHeartbeat]:
        ...

    async def list_waiting_parent_run_ids(self, *, limit: int = 200) -> list[str]:
        """Return run_ids currently parked in `waiting_for_subtasks` for recovery reconciliation."""
        ...

    async def create_cron(
        self,
        *,
        schedule: str,
        user_id: str = "default_user",
        thread_id: str | None = None,
        graph_id: str = "orchestrator",
        input_data: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        webhook_url: str | None = None,
        next_run_at: Any = None,
    ) -> CronRecord:
        ...

    async def get_cron(self, cron_id: str) -> CronRecord | None:
        ...

    async def list_crons(
        self,
        *,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[CronRecord]:
        ...

    async def delete_cron(self, cron_id: str) -> bool:
        ...

    async def claim_due_crons(
        self,
        *,
        next_run_fn: Any,
        limit: int = 20,
    ) -> list[CronRecord]:
        ...
