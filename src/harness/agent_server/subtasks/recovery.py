"""Background crash-recovery sweeper for stale subtask leases and missed heartbeats."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from harness.agent_server.pubsub.base import PubSubBroker
from harness.agent_server.queue.models import TERMINAL_RUN_STATUSES
from harness.agent_server.subtasks.models import SubtaskRecord, SubtaskRetryPolicy
from harness.agent_server.subtasks.store import SubtaskStore

if TYPE_CHECKING:
    from harness.agent_server.orchestration.manager import SubtaskOrchestrationManager

logger = logging.getLogger(__name__)


class SubtaskRecoverySweeper:
    """Periodically detects expired subtask leases/heartbeats and recovers them safely.

    - Retryable expired subtasks (`attempt < max_attempts`) are rescheduled to `pending`
      with jittered exponential backoff (`available_at`).
    - Exhausted expired subtasks (`attempt >= max_attempts`) are marked permanent `error`
      and passed to `SubtaskOrchestrationManager.handle_subtask_terminal()` so downstream
      DAG dependents cascade and the parent run auto-resumes instead of hanging forever.
    - Already-`success` sibling subtasks are never touched or re-executed.
    """

    def __init__(
        self,
        *,
        subtask_store: SubtaskStore,
        orchestration_manager: SubtaskOrchestrationManager,
        pubsub_broker: PubSubBroker,
        retry_policy: SubtaskRetryPolicy | None = None,
        sweep_interval_s: float = 5.0,
        stale_heartbeat_s: float | None = None,
    ) -> None:
        self._subtask_store = subtask_store
        self._manager = orchestration_manager
        self._broker = pubsub_broker
        self._retry_policy = retry_policy or SubtaskRetryPolicy()
        self._sweep_interval_s = max(0.05, float(sweep_interval_s))
        self._stale_heartbeat_s = stale_heartbeat_s
        self._task: asyncio.Task[None] | None = None
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    async def sweep_once(self) -> tuple[list[SubtaskRecord], list[SubtaskRecord]]:
        """Run one immediate recovery sweep. Returns `(rescheduled, permanently_failed)`."""
        rescheduled, permanently_failed = await self._subtask_store.reclaim_stale_subtasks(
            retry_policy=self._retry_policy,
            stale_heartbeat_s=self._stale_heartbeat_s,
        )

        for st in rescheduled:
            logger.warning(
                "Recovered stale subtask %s (parent=%s, attempt=%d/%d); rescheduled to %s.",
                st.task_id,
                st.parent_run_id,
                st.attempt,
                st.max_attempts,
                st.available_at.isoformat(),
            )
            await self._broker.publish_wake(str(st.task_id))

        for failed in permanently_failed:
            logger.error(
                "Subtask %s (parent=%s) exhausted max_attempts=%d after lease expiry; marking permanent error.",
                failed.task_id,
                failed.parent_run_id,
                failed.max_attempts,
            )
            await self._manager.handle_subtask_terminal(failed)

        # Reconcile stranded `waiting_for_subtasks` parents (e.g. crash/Redis glitch between park & resume)
        queue_store = getattr(self._manager, "_queue_store", None)
        if queue_store is not None:
            if hasattr(queue_store, "list_waiting_parent_run_ids"):
                try:
                    waiting_parents = await queue_store.list_waiting_parent_run_ids()
                    for parent_run_id in waiting_parents:
                        await self._manager.try_resume_parent_now(parent_run_id)
                except Exception as exc:
                    logger.debug("Stranded parent reconciliation error: %s", exc)

            # Cancel orphaned active subtasks whose parent run is already terminal (failed/expired/cancelled)
            if hasattr(self._subtask_store, "list_active_parent_run_ids"):
                try:
                    active_parents = await self._subtask_store.list_active_parent_run_ids()
                    for parent_run_id in active_parents:
                        parent = await queue_store.get_run(parent_run_id)
                        if parent is not None and parent.status in TERMINAL_RUN_STATUSES:
                            logger.warning(
                                "Cancelling orphaned subtasks for terminal parent run %s (status=%s).",
                                parent_run_id,
                                parent.status,
                            )
                            await self._manager.cancel_parent_subtasks(
                                parent_run_id,
                                reason=f"Parent run reached terminal status {parent.status!r}.",
                            )
                except Exception as exc:
                    logger.debug("Orphan subtask cleanup error: %s", exc)

        return rescheduled, permanently_failed

    def start(self) -> None:
        """Start the background periodic sweeper task."""
        if self.is_running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="harness-subtask-recovery-sweeper")

    async def stop(self) -> None:
        """Stop the background sweeper cleanly."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(self._sweep_interval_s)
                if not self._running:
                    break
                await self.sweep_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Subtask recovery sweeper error: %s", exc)
