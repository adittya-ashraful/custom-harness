"""Parent-child lifecycle coordination: completion unlocking, atomic single-resume, and cascading cancel."""

from __future__ import annotations

import logging
from typing import Any

from harness.agent_server.orchestration.aggregator import SubtaskAggregator
from harness.agent_server.pubsub.base import PubSubBroker
from harness.agent_server.queue.base import QueueStore
from harness.agent_server.queue.models import RunRecord
from harness.agent_server.subtasks.models import SubtaskRecord
from harness.agent_server.subtasks.store import SubtaskStore

logger = logging.getLogger(__name__)


class SubtaskOrchestrationManager:
    """Coordinates subtask completion, DAG unlocking, atomic parent resume, and cascading cancellation."""

    def __init__(
        self,
        *,
        queue_store: QueueStore,
        subtask_store: SubtaskStore,
        pubsub_broker: PubSubBroker,
        aggregator: SubtaskAggregator | None = None,
    ) -> None:
        self._queue_store = queue_store
        self._subtask_store = subtask_store
        self._broker = pubsub_broker
        self._aggregator = aggregator or SubtaskAggregator()

    @property
    def subtask_store(self) -> SubtaskStore:
        return self._subtask_store

    async def handle_subtask_terminal(self, subtask: SubtaskRecord) -> RunRecord | None:
        """Process a subtask reaching terminal state (`success`, `error`, or `cancelled`).

        Steps:
        1. Unlock any `blocked` dependents whose `depends_on` are satisfied (or cancel
           downstream dependents if upstream failed/cancelled).
        2. Publish `harness:subtask:completed` (and forward progress onto the parent's SSE stream).
        3. Wake workers for any newly unblocked `pending` subtasks.
        4. Atomically check if ALL subtasks for `parent_run_id` are terminal; if so,
           transition the parent `waiting_for_subtasks -> pending` **exactly once** and
           publish a wake signal so a worker resumes the parent immediately.
        """
        parent_run_id = subtask.parent_run_id

        # 1. Unlock DAG dependents (and cascade upstream failures so parent never deadlocks)
        unblocked, cascaded_cancelled = await self._subtask_store.unlock_dependents(
            parent_run_id=parent_run_id
        )

        # 2. Broadcast subtask completion event (plus any auto-cancelled downstream nodes)
        await self._broadcast_subtask_event(subtask)
        for cascaded in cascaded_cancelled:
            await self._broadcast_subtask_event(cascaded)

        # 3. Wake workers for newly unblocked subtasks
        if unblocked:
            for ready_st in unblocked:
                await self._broker.publish_wake(str(ready_st.task_id))

        # 4. Atomic single-resume check (SELECT ... FOR UPDATE + WHERE status='waiting_for_subtasks')
        return await self.try_resume_parent_now(parent_run_id)

    async def try_resume_parent_now(self, parent_run_id: str) -> RunRecord | None:
        """Atomically re-enqueue `parent_run_id` if it is parked and all subtasks are terminal."""
        resumed_parent = await self._subtask_store.try_resume_parent_if_all_terminal(
            parent_run_id=parent_run_id,
            command_builder=lambda sts: self._aggregator.build_resume_command(sts),
            queue_store=self._queue_store,
        )
        if resumed_parent is not None:
            logger.info(
                "All subtasks terminal for parent run %s; atomically re-enqueued parent for resume.",
                parent_run_id,
            )
            await self._broker.publish_wake(resumed_parent.run_id)
        return resumed_parent

    async def cancel_parent_subtasks(
        self,
        parent_run_id: str,
        *,
        reason: str = "Parent run cancelled.",
    ) -> list[SubtaskRecord]:
        """Cascade cancellation from a parent run to all non-terminal child subtasks."""
        cancelled, running_task_ids = await self._subtask_store.cancel_subtasks_for_parent(
            parent_run_id=parent_run_id,
            reason=reason,
        )
        for tid in running_task_ids:
            await self._broker.publish_subtask_control(
                tid,
                "cancel",
                {"parent_run_id": parent_run_id, "reason": reason},
            )
        for st in cancelled:
            await self._broadcast_subtask_event(st)
        return cancelled

    async def _broadcast_subtask_event(self, subtask: SubtaskRecord) -> None:
        payload: dict[str, Any] = {
            "parent_run_id": subtask.parent_run_id,
            "parent_thread_id": subtask.parent_thread_id,
            "task_id": str(subtask.task_id),
            "subtask_thread_id": subtask.subtask_thread_id,
            "idempotency_key": subtask.idempotency_key,
            "agent_type": subtask.agent_type,
            "status": subtask.status,
            "attempt": subtask.attempt,
            "error": subtask.error,
        }
        try:
            await self._broker.publish_subtask_event(payload)
        except Exception as exc:
            logger.warning("Failed to publish harness:subtask:completed event: %s", exc)

        # Also forward subtask lifecycle update onto parent run's SSE stream so live clients see progress
        try:
            await self._broker.publish_event(
                subtask.parent_run_id,
                "subtask",
                payload,
            )
        except Exception as exc:
            logger.debug("Could not forward subtask event to parent SSE stream: %s", exc)
