"""Dual-level concurrency scheduler enforcing N_JOBS_PER_WORKER and MAX_SUBAGENTS_PER_RUN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from harness.agent_server.queue.base import QueueStore
from harness.agent_server.queue.models import RunRecord
from harness.agent_server.subtasks.models import SubtaskRecord
from harness.agent_server.subtasks.store import SubtaskStore

WorkKind = Literal["run", "subtask"]


@dataclass(frozen=True, slots=True)
class ClaimedWork:
    """Tagged work item claimed by the unified worker slot scheduler."""

    kind: WorkKind
    run: RunRecord | None = None
    subtask: SubtaskRecord | None = None


class DualConcurrencyScheduler:
    """Enforces accurate dual-level concurrency with zero double-counting.

    - **Worker level (`n_jobs_per_worker`):** Parent runs and child subtasks share a
      single unified pool of slots (`len(active_runs) + len(active_subtasks) <= n_jobs_per_worker`).
    - **Parent-run level (`max_subagents_per_run`):** Enforced atomically inside
      `SubtaskStore.claim_next_subtask(...)` across all distributed worker containers.
    """

    def __init__(
        self,
        *,
        n_jobs_per_worker: int = 10,
        max_subagents_per_run: int = 5,
    ) -> None:
        self._n_jobs_per_worker = max(1, int(n_jobs_per_worker))
        self._max_subagents_per_run = max(1, int(max_subagents_per_run))
        self._active_run_ids: set[str] = set()
        self._active_subtask_ids: set[str] = set()
        self._max_observed_total: int = 0
        self._max_observed_subtasks: int = 0
        self._prefer_subtask_next: bool = False

    @property
    def n_jobs_per_worker(self) -> int:
        return self._n_jobs_per_worker

    @property
    def max_subagents_per_run(self) -> int:
        return self._max_subagents_per_run

    @property
    def active_runs(self) -> int:
        return len(self._active_run_ids)

    @property
    def active_subtasks(self) -> int:
        return len(self._active_subtask_ids)

    @property
    def total_active(self) -> int:
        return len(self._active_run_ids) + len(self._active_subtask_ids)

    @property
    def max_observed_total(self) -> int:
        return self._max_observed_total

    @property
    def max_observed_subtasks(self) -> int:
        return self._max_observed_subtasks

    def has_free_slot(self) -> bool:
        return self.total_active < self._n_jobs_per_worker

    def free_slots(self) -> int:
        return max(0, self._n_jobs_per_worker - self.total_active)

    def mark_run_active(self, run_id: str) -> None:
        self._active_run_ids.add(run_id)
        self._max_observed_total = max(self._max_observed_total, self.total_active)

    def mark_run_finished(self, run_id: str) -> None:
        self._active_run_ids.discard(run_id)

    def mark_subtask_active(self, task_id: str) -> None:
        self._active_subtask_ids.add(task_id)
        self._max_observed_total = max(self._max_observed_total, self.total_active)
        self._max_observed_subtasks = max(self._max_observed_subtasks, self.active_subtasks)

    def mark_subtask_finished(self, task_id: str) -> None:
        self._active_subtask_ids.discard(task_id)

    async def claim_next_work(
        self,
        *,
        worker_id: str,
        queue_store: QueueStore,
        subtask_store: SubtaskStore | None,
        run_lease_ttl_s: float,
        subtask_lease_ttl_s: float,
    ) -> ClaimedWork | None:
        """Fairly claim either a parent run or an eligible subtask if a worker slot is free."""
        if not self.has_free_slot():
            return None

        if subtask_store is None:
            run = await queue_store.claim_next_run(
                worker_id=worker_id,
                lease_ttl_s=run_lease_ttl_s,
            )
            return ClaimedWork(kind="run", run=run) if run is not None else None

        # Alternate preference between runs and subtasks to avoid starvation under heavy load
        order: tuple[WorkKind, WorkKind] = (
            ("subtask", "run") if self._prefer_subtask_next else ("run", "subtask")
        )
        self._prefer_subtask_next = not self._prefer_subtask_next

        for kind in order:
            if kind == "run":
                run = await queue_store.claim_next_run(
                    worker_id=worker_id,
                    lease_ttl_s=run_lease_ttl_s,
                )
                if run is not None:
                    return ClaimedWork(kind="run", run=run)
            else:
                subtask = await subtask_store.claim_next_subtask(
                    worker_id=worker_id,
                    lease_ttl_s=subtask_lease_ttl_s,
                    max_subagents_per_run=self._max_subagents_per_run,
                )
                if subtask is not None:
                    return ClaimedWork(kind="subtask", subtask=subtask)

        return None
