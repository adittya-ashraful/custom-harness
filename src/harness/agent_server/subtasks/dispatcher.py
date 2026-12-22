"""Durable subtask dispatcher: DAG validation, idempotent fan-out, and zero-deadlock parent parking."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

from langgraph.types import interrupt

from harness.agent_server.pubsub.base import PubSubBroker
from harness.agent_server.subtasks.models import (
    TERMINAL_SUBTASK_STATUSES,
    SubtaskRecord,
    SubtaskSpecInput,
)
from harness.agent_server.subtasks.store import SubtaskStore
from harness.core.spawner import merge_worker_deltas
from harness.state import VFSRecord

WAITING_FOR_SUBTASKS_INTERRUPT_TYPE = "waiting_for_subtasks"


def _compute_wave_batch_id(parent_run_id: str, specs: Sequence[SubtaskSpecInput]) -> str:
    """Deterministic wave batch_id so crash-replays reuse the same wave while Wave 2 gets a distinct ID."""
    keys = sorted(spec.resolved_idempotency_key() for spec in specs)
    raw = f"{parent_run_id}:{'|'.join(keys)}"
    return f"batch_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


class SubtaskDispatcher:
    """Enqueues durable sub-agent batches idempotently and parks the parent via LangGraph interrupt.

    Guarantees:
    - Cyclic or malformed `depends_on` DAGs are rejected before inserting any rows.
    - Re-invoking with the same `(parent_run_id, idempotency_key)` after a crash-replay
      reuses existing/completed subtasks without duplicating execution.
    - Parent never blocks its worker slot waiting on children: it checkpoints via
      `interrupt({"type": "waiting_for_subtasks", ...})` so `QueueWorker` transitions
      the parent to `waiting_for_subtasks` and releases its thread lease and slot immediately.
    """

    def __init__(
        self,
        *,
        subtask_store: SubtaskStore,
        pubsub_broker: PubSubBroker,
        default_max_attempts: int = 3,
    ) -> None:
        self._subtask_store = subtask_store
        self._broker = pubsub_broker
        self._default_max_attempts = max(1, int(default_max_attempts))

    async def dispatch_subtasks(
        self,
        *,
        parent_run_id: str,
        parent_thread_id: str,
        specs: Sequence[SubtaskSpecInput],
    ) -> list[SubtaskRecord]:
        """Validate DAG, idempotently enqueue all subtasks, and wake workers for ready tasks."""
        if not specs:
            return []

        from harness.agent_server.orchestration.dependency import validate_subtask_dag

        existing = await self._subtask_store.list_subtasks_for_parent(parent_run_id)
        existing_ids = {str(st.task_id) for st in existing} | {
            st.idempotency_key for st in existing
        }
        validate_subtask_dag(specs, existing_ids=existing_ids)

        records = await self._subtask_store.enqueue_batch(
            parent_run_id=parent_run_id,
            parent_thread_id=parent_thread_id,
            specs=specs,
            default_max_attempts=self._default_max_attempts,
        )

        # Wake worker containers for every ready `pending` subtask
        for rec in records:
            if rec.status == "pending":
                await self._broker.publish_wake(str(rec.task_id))

        return records

    async def dispatch_and_park(
        self,
        *,
        parent_run_id: str,
        parent_thread_id: str,
        specs: Sequence[SubtaskSpecInput],
        base_files: dict[str, VFSRecord] | None = None,
    ) -> dict[str, Any]:
        """Idempotently fan out subtasks and park parent until all reach terminal status.

        When all dispatched subtasks are already terminal (e.g. during parent resume or
        post-crash replay), returns the aggregated results directly without re-parking.
        """
        from harness.agent_server.orchestration.aggregator import SubtaskAggregator

        batch_id = _compute_wave_batch_id(parent_run_id, specs)
        batched_specs = [
            spec if spec.batch_id else spec.model_copy(update={"batch_id": batch_id})
            for spec in specs
        ]
        records = await self.dispatch_subtasks(
            parent_run_id=parent_run_id,
            parent_thread_id=parent_thread_id,
            specs=batched_specs,
        )

        live_base_files = dict(base_files) if base_files is not None else {}

        if all(r.status in TERMINAL_SUBTASK_STATUSES for r in records):
            return SubtaskAggregator.build_resume_payload(
                records,
                existing_parent_files=live_base_files,
            )

        park_payload = {
            "type": WAITING_FOR_SUBTASKS_INTERRUPT_TYPE,
            "parent_run_id": parent_run_id,
            "parent_thread_id": parent_thread_id,
            "batch_id": batch_id,
            "task_ids": [str(r.task_id) for r in records],
            "subtasks": [
                {
                    "task_id": str(r.task_id),
                    "batch_id": r.batch_id or batch_id,
                    "idempotency_key": r.idempotency_key,
                    "agent_type": r.agent_type,
                    "status": r.status,
                    "depends_on": list(r.depends_on),
                }
                for r in records
            ],
        }
        resumed = interrupt(park_payload)
        id_set = {str(r.task_id) for r in records}

        if isinstance(resumed, dict) and resumed.get("type") == "subtasks_completed":
            # Scope results strictly to THIS wave's `records` so Wave-1 deltas are never
            # re-applied during Wave-2, and merge deltas authoritatively against live `base_files`
            # so pre-existing parent files never trigger false conflicts.
            raw_entries = [
                dict(e)
                for e in (resumed.get("results") or [])
                if isinstance(e, dict) and str(e.get("task_id") or "") in id_set
            ]
            if len(raw_entries) == len(id_set):
                has_entry_deltas = any("delta" in e for e in raw_entries)
                if has_entry_deltas or resumed.get("delta_deferred"):
                    deltas_input: list[tuple[str, dict[str, VFSRecord], dict[str, str] | None]] = []
                    for entry in raw_entries:
                        edelta = entry.get("delta")
                        if isinstance(edelta, dict) and edelta:
                            ebv = entry.get("base_versions")
                            deltas_input.append(
                                (
                                    str(entry["task_id"]),
                                    edelta,
                                    ebv if isinstance(ebv, dict) else None,
                                )
                            )
                    merged_delta, conflicts_by_task = (
                        merge_worker_deltas(live_base_files, deltas_input)
                        if deltas_input
                        else ({}, {})
                    )
                    for entry in raw_entries:
                        entry["conflicts"] = list(conflicts_by_task.get(str(entry["task_id"]), []))
                    return {
                        **resumed,
                        "delta_deferred": False,
                        "total": len(raw_entries),
                        "results": raw_entries,
                        "merged_delta": merged_delta,
                        "conflicts_by_task": conflicts_by_task,
                    }
                return {
                    **resumed,
                    "total": len(raw_entries),
                    "results": raw_entries,
                }

        # Fallback: rebuild strictly scoped to this wave's `records` directly from DB
        refreshed = await self._subtask_store.list_subtasks_for_parent(parent_run_id)
        scoped = [st for st in refreshed if str(st.task_id) in id_set]
        return SubtaskAggregator.build_resume_payload(
            scoped,
            existing_parent_files=live_base_files,
        )
