"""Durable SubtaskStore (PostgreSQL + In-Memory) with idempotency, ack/nack, fencing, and atomic resume."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Callable, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from harness.agent_server.queue.base import QueueStore
from harness.agent_server.queue.models import RunRecord
from harness.agent_server.subtasks.models import (
    ACTIVE_SUBTASK_STATUSES,
    TERMINAL_SUBTASK_STATUSES,
    SubtaskLeaseLostError,
    SubtaskRecord,
    SubtaskRetryPolicy,
    SubtaskSpecInput,
    SubtaskStatus,
    make_subtask_thread_id,
    utc_now,
)

_SUBTASK_DDL_PATH = (
    Path(__file__).resolve().parents[4] / "migrations" / "002_agent_subtasks.sql"
)

_FALLBACK_SUBTASK_DDL = """
ALTER TABLE agent_runs
    ADD COLUMN IF NOT EXISTS parent_run_id TEXT REFERENCES agent_runs(run_id) ON DELETE CASCADE;
ALTER TABLE agent_runs
    ADD COLUMN IF NOT EXISTS cancel_requested BOOLEAN NOT NULL DEFAULT FALSE;
CREATE TABLE IF NOT EXISTS agent_subtasks (
    task_id UUID PRIMARY KEY,
    parent_run_id TEXT NOT NULL REFERENCES agent_runs(run_id) ON DELETE CASCADE,
    parent_thread_id TEXT NOT NULL,
    subtask_thread_id TEXT NOT NULL UNIQUE,
    batch_id TEXT,
    idempotency_key TEXT NOT NULL,
    agent_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    depends_on JSONB NOT NULL DEFAULT '[]'::jsonb,
    input JSONB NOT NULL DEFAULT '{}'::jsonb,
    result JSONB,
    error TEXT,
    attempt INT NOT NULL DEFAULT 0,
    max_attempts INT NOT NULL DEFAULT 3,
    available_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    worker_id TEXT,
    fencing_token BIGINT NOT NULL DEFAULT 0,
    heartbeat_at TIMESTAMPTZ,
    lease_expires_at TIMESTAMPTZ,
    acked_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_agent_subtasks_parent_idempotency UNIQUE (parent_run_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS idx_agent_subtasks_parent_status
    ON agent_subtasks (parent_run_id, status);
CREATE INDEX IF NOT EXISTS idx_agent_subtasks_claim
    ON agent_subtasks (status, available_at ASC, created_at ASC)
    WHERE status = 'pending';
CREATE INDEX IF NOT EXISTS idx_agent_subtasks_running_lease
    ON agent_subtasks (lease_expires_at ASC)
    WHERE status = 'running';
"""


def _to_jsonb(value: Any) -> Jsonb | None:
    if value is None:
        return None
    safe = json.loads(json.dumps(value, default=str))
    return Jsonb(safe)


def _as_uuid(val: UUID | str) -> UUID:
    return val if isinstance(val, UUID) else UUID(str(val))


def _row_to_subtask(row: dict[str, Any]) -> SubtaskRecord:
    raw_deps = row.get("depends_on") or []
    deps = [str(d) for d in raw_deps] if isinstance(raw_deps, list) else []
    return SubtaskRecord(
        task_id=_as_uuid(row["task_id"]),
        parent_run_id=str(row["parent_run_id"]),
        parent_thread_id=str(row["parent_thread_id"]),
        subtask_thread_id=str(row["subtask_thread_id"]),
        idempotency_key=str(row["idempotency_key"]),
        batch_id=row.get("batch_id"),
        agent_type=str(row["agent_type"]),
        status=row["status"],
        depends_on=deps,
        input=dict(row.get("input") or {}),
        result=row.get("result"),
        error=row.get("error"),
        attempt=int(row.get("attempt") or 0),
        max_attempts=int(row.get("max_attempts") or 3),
        available_at=row["available_at"],
        worker_id=row.get("worker_id"),
        fencing_token=int(row.get("fencing_token") or 0),
        heartbeat_at=row.get("heartbeat_at"),
        lease_expires_at=row.get("lease_expires_at"),
        acked_at=row.get("acked_at"),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _resolve_batch_dependencies(
    specs: Sequence[SubtaskSpecInput],
    existing_by_key: dict[str, SubtaskRecord],
    *,
    default_max_attempts: int,
) -> list[tuple[UUID, str, str, SubtaskSpecInput, list[str], int]]:
    """Assign/reuse UUIDs and resolve sibling `idempotency_key` references inside `depends_on`."""
    planned: list[tuple[UUID, str, str, SubtaskSpecInput, int]] = []
    key_to_task_id: dict[str, str] = {
        k: str(rec.task_id) for k, rec in existing_by_key.items()
    }

    for spec in specs:
        ikey = spec.resolved_idempotency_key()
        if ikey in existing_by_key:
            rec = existing_by_key[ikey]
            tid, sub_tid = rec.task_id, rec.subtask_thread_id
        else:
            tid, sub_tid = make_subtask_thread_id(spec.task_id)
            key_to_task_id[ikey] = str(tid)
        max_att = spec.max_attempts if spec.max_attempts is not None else default_max_attempts
        planned.append((tid, sub_tid, ikey, spec, max_att))

    resolved: list[tuple[UUID, str, str, SubtaskSpecInput, list[str], int]] = []
    for tid, sub_tid, ikey, spec, max_att in planned:
        dep_ids: list[str] = []
        for raw_dep in spec.depends_on:
            dep_str = str(raw_dep).strip()
            if not dep_str:
                continue
            dep_ids.append(key_to_task_id.get(dep_str, dep_str))
        resolved.append((tid, sub_tid, ikey, spec, dep_ids, max_att))
    return resolved


CommandBuilder = Callable[[list[SubtaskRecord]], dict[str, Any]]


class SubtaskStore(Protocol):
    """Durable subtask storage interface supporting idempotency, ack/nack, DAG, and atomic resume."""

    async def setup(self) -> None:
        ...

    async def enqueue_batch(
        self,
        *,
        parent_run_id: str,
        parent_thread_id: str,
        specs: Sequence[SubtaskSpecInput],
        default_max_attempts: int = 3,
    ) -> list[SubtaskRecord]:
        ...

    async def get_subtask(self, task_id: UUID | str) -> SubtaskRecord | None:
        ...

    async def list_subtasks_for_parent(self, parent_run_id: str) -> list[SubtaskRecord]:
        ...

    async def list_subtasks_for_thread(
        self,
        parent_thread_id: str,
        *,
        detached_only: bool = False,
    ) -> list[SubtaskRecord]:
        ...

    async def mark_subtask_waiting(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        interrupts: list[Any],
        partial_result: dict[str, Any] | None = None,
    ) -> SubtaskRecord:
        ...

    async def cancel_single_subtask(
        self,
        *,
        task_id: UUID | str,
        reason: str = "Cancelled by supervisor.",
    ) -> tuple[SubtaskRecord, bool]:
        """Cancel a single subtask by task_id. Returns `(record, was_running)`."""
        ...

    async def retry_single_subtask(
        self,
        *,
        task_id: UUID | str,
    ) -> SubtaskRecord:
        """Reset a failed/cancelled subtask back to `pending` for immediate retry."""
        ...

    async def requeue_subtask_with_followup(
        self,
        *,
        task_id: UUID | str,
        message: str,
        strategy: str = "interrupt",
        base_versions: dict[str, str] | None = None,
    ) -> tuple[SubtaskRecord, bool]:
        """Queue or immediately restart a durable subtask with follow-up instructions on its thread."""
        ...

    async def mark_subtask_delivered(self, task_id: UUID | str) -> bool:
        """Mark a terminal detached subtask's output/delta as delivered to its parent."""
        ...

    async def claim_next_subtask(
        self,
        *,
        worker_id: str,
        lease_ttl_s: float = 30.0,
        max_subagents_per_run: int = 5,
    ) -> SubtaskRecord | None:
        ...

    async def heartbeat_subtask(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        lease_ttl_s: float = 30.0,
    ) -> bool:
        ...

    async def ack_subtask(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        result: dict[str, Any],
    ) -> SubtaskRecord:
        ...

    async def nack_subtask(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        error: str,
        retryable: bool = True,
        retry_policy: SubtaskRetryPolicy | None = None,
    ) -> tuple[SubtaskRecord, bool]:
        """Negatively acknowledge a subtask. Returns `(record, is_terminal)`."""
        ...

    async def mark_cancelled_by_worker(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        reason: str = "Cancelled by parent run.",
    ) -> SubtaskRecord:
        ...

    async def release_subtask_for_shutdown(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
    ) -> bool:
        ...

    async def reclaim_stale_subtasks(
        self,
        *,
        retry_policy: SubtaskRetryPolicy,
        stale_heartbeat_s: float | None = None,
    ) -> tuple[list[SubtaskRecord], list[SubtaskRecord]]:
        """Reclaim expired/stale running subtasks. Returns `(rescheduled, permanently_failed)`."""
        ...

    async def unlock_dependents(
        self,
        *,
        parent_run_id: str,
    ) -> tuple[list[SubtaskRecord], list[SubtaskRecord]]:
        """Promote satisfied `blocked` tasks to `pending`, cancel tasks whose upstream failed."""
        ...

    async def cancel_subtasks_for_parent(
        self,
        *,
        parent_run_id: str,
        reason: str = "Parent run cancelled.",
    ) -> tuple[list[SubtaskRecord], list[str]]:
        """Cancel all non-terminal subtasks for `parent_run_id`. Returns `(cancelled, running_task_ids)`."""
        ...

    async def list_active_parent_run_ids(self, *, limit: int = 200) -> list[str]:
        """Return distinct `parent_run_id` values that currently have active subtasks."""
        ...

    async def try_resume_parent_if_all_terminal(
        self,
        *,
        parent_run_id: str,
        command_builder: CommandBuilder,
        queue_store: QueueStore,
    ) -> RunRecord | None:
        """Atomically check all subtasks terminal and transition parent `waiting_for_subtasks -> pending` once."""
        ...


class InMemorySubtaskStore:
    """Asyncio-locked in-memory `SubtaskStore` mirroring Postgres SKIP LOCKED, fencing, and atomic resume."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._tasks: dict[str, SubtaskRecord] = {}
        self._parent_idempotency: dict[tuple[str, str], str] = {}
        self._parent_resume_locks: dict[str, asyncio.Lock] = {}

    def _resume_lock_for(self, parent_run_id: str) -> asyncio.Lock:
        lk = self._parent_resume_locks.get(parent_run_id)
        if lk is None:
            lk = asyncio.Lock()
            self._parent_resume_locks[parent_run_id] = lk
        return lk

    async def setup(self) -> None:
        return None

    async def enqueue_batch(
        self,
        *,
        parent_run_id: str,
        parent_thread_id: str,
        specs: Sequence[SubtaskSpecInput],
        default_max_attempts: int = 3,
    ) -> list[SubtaskRecord]:
        async with self._lock:
            existing_by_key = {
                rec.idempotency_key: rec
                for rec in self._tasks.values()
                if rec.parent_run_id == parent_run_id
            }
            resolved = _resolve_batch_dependencies(
                specs,
                existing_by_key,
                default_max_attempts=default_max_attempts,
            )

            now = utc_now()
            result_records: list[SubtaskRecord] = []
            for tid, sub_tid, ikey, spec, dep_ids, max_att in resolved:
                existing_id = self._parent_idempotency.get((parent_run_id, ikey))
                if existing_id is not None and existing_id in self._tasks:
                    result_records.append(copy.deepcopy(self._tasks[existing_id]))
                    continue

                initial_status: SubtaskStatus = "blocked" if dep_ids else "pending"
                rec = SubtaskRecord(
                    task_id=tid,
                    parent_run_id=parent_run_id,
                    parent_thread_id=parent_thread_id,
                    subtask_thread_id=sub_tid,
                    idempotency_key=ikey,
                    batch_id=spec.batch_id,
                    agent_type=spec.agent_type,
                    status=initial_status,
                    depends_on=list(dep_ids),
                    input=copy.deepcopy(spec.input),
                    attempt=0,
                    max_attempts=max_att,
                    available_at=now,
                    created_at=now,
                    updated_at=now,
                )
                self._tasks[str(tid)] = rec
                self._parent_idempotency[(parent_run_id, ikey)] = str(tid)
                result_records.append(copy.deepcopy(rec))

            # Immediately unlock any newly added task whose pre-existing deps are already `success`
            self._unlock_dependents_unlocked(parent_run_id)
            return [copy.deepcopy(self._tasks[str(r.task_id)]) for r in result_records]

    async def get_subtask(self, task_id: UUID | str) -> SubtaskRecord | None:
        async with self._lock:
            rec = self._tasks.get(str(_as_uuid(task_id)))
            return copy.deepcopy(rec) if rec is not None else None

    async def list_subtasks_for_parent(self, parent_run_id: str) -> list[SubtaskRecord]:
        async with self._lock:
            items = [
                copy.deepcopy(r)
                for r in self._tasks.values()
                if r.parent_run_id == parent_run_id
            ]
            items.sort(key=lambda r: (r.created_at, str(r.task_id)))
            return items

    async def list_subtasks_for_thread(
        self,
        parent_thread_id: str,
        *,
        detached_only: bool = False,
    ) -> list[SubtaskRecord]:
        async with self._lock:
            items = [
                copy.deepcopy(r)
                for r in self._tasks.values()
                if r.parent_thread_id == parent_thread_id
                and (not detached_only or bool(r.input.get("detached")))
            ]
            items.sort(key=lambda r: (r.created_at, str(r.task_id)))
            return items

    async def mark_subtask_waiting(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        interrupts: list[Any],
        partial_result: dict[str, Any] | None = None,
    ) -> SubtaskRecord:
        async with self._lock:
            rec = self._tasks.get(str(_as_uuid(task_id)))
            if (
                rec is None
                or rec.status != "running"
                or rec.worker_id != worker_id
                or rec.fencing_token != fencing_token
            ):
                raise SubtaskLeaseLostError(
                    f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                    f"cannot mark subtask {task_id!r} waiting."
                )
            now = utc_now()
            payload = dict(partial_result or {})
            payload["interrupts"] = copy.deepcopy(interrupts)
            rec.status = "waiting"
            rec.result = payload
            rec.worker_id = None
            rec.heartbeat_at = None
            rec.lease_expires_at = None
            rec.updated_at = now
            return copy.deepcopy(rec)

    async def cancel_single_subtask(
        self,
        *,
        task_id: UUID | str,
        reason: str = "Cancelled by supervisor.",
    ) -> tuple[SubtaskRecord, bool]:
        async with self._lock:
            rec = self._tasks.get(str(_as_uuid(task_id)))
            if rec is None:
                raise KeyError(f"Unknown subtask {task_id!r}.")
            if rec.status in TERMINAL_SUBTASK_STATUSES:
                return copy.deepcopy(rec), False
            was_running = rec.status == "running"
            now = utc_now()
            rec.status = "cancelled"
            rec.error = reason
            rec.lease_expires_at = None
            rec.updated_at = now
            return copy.deepcopy(rec), was_running

    async def retry_single_subtask(
        self,
        *,
        task_id: UUID | str,
    ) -> SubtaskRecord:
        async with self._lock:
            rec = self._tasks.get(str(_as_uuid(task_id)))
            if rec is None:
                raise KeyError(f"Unknown subtask {task_id!r}.")
            if rec.status not in ("error", "cancelled", "waiting"):
                raise RuntimeError(
                    f"Cannot retry subtask {task_id!r} in status {rec.status!r}."
                )
            now = utc_now()
            rec.status = "pending"
            rec.error = None
            rec.worker_id = None
            rec.heartbeat_at = None
            rec.lease_expires_at = None
            rec.attempt = 0
            rec.available_at = now
            rec.updated_at = now
            return copy.deepcopy(rec)

    async def requeue_subtask_with_followup(
        self,
        *,
        task_id: UUID | str,
        message: str,
        strategy: str = "interrupt",
        base_versions: dict[str, str] | None = None,
    ) -> tuple[SubtaskRecord, bool]:
        async with self._lock:
            rec = self._tasks.get(str(_as_uuid(task_id)))
            if rec is None:
                raise KeyError(f"Unknown subtask {task_id!r}.")
            if rec.status == "cancelled":
                raise RuntimeError(f"Subtask {task_id!r} was cancelled and cannot receive updates.")
            now = utc_now()
            was_running = rec.status == "running"
            followups = list(rec.input.get("followup_messages") or [])
            followups.append(message.strip())
            rec.input["followup_messages"] = followups
            rec.input["delivered"] = False
            if base_versions is not None:
                rec.input["base_versions"] = dict(base_versions)

            if strategy == "enqueue" and was_running:
                rec.updated_at = now
                return copy.deepcopy(rec), False

            rec.status = "pending"
            rec.error = None
            rec.worker_id = None
            rec.heartbeat_at = None
            rec.lease_expires_at = None
            rec.attempt = max(0, rec.attempt - 1)
            rec.available_at = now
            rec.updated_at = now
            return copy.deepcopy(rec), was_running

    async def mark_subtask_delivered(self, task_id: UUID | str) -> bool:
        async with self._lock:
            rec = self._tasks.get(str(_as_uuid(task_id)))
            if rec is None:
                return False
            if rec.input.get("delivered"):
                return False
            rec.input["delivered"] = True
            rec.updated_at = utc_now()
            return True

    async def claim_next_subtask(
        self,
        *,
        worker_id: str,
        lease_ttl_s: float = 30.0,
        max_subagents_per_run: int = 5,
    ) -> SubtaskRecord | None:
        async with self._lock:
            now = utc_now()
            running_by_parent: dict[str, int] = {}
            for rec in self._tasks.values():
                if rec.status == "running":
                    running_by_parent[rec.parent_run_id] = (
                        running_by_parent.get(rec.parent_run_id, 0) + 1
                    )

            candidates = [
                rec
                for rec in self._tasks.values()
                if rec.status == "pending"
                and rec.available_at <= now
                and running_by_parent.get(rec.parent_run_id, 0) < max_subagents_per_run
            ]
            if not candidates:
                return None

            candidates.sort(key=lambda r: (r.available_at, r.created_at, str(r.task_id)))
            chosen = candidates[0]
            chosen.status = "running"
            chosen.worker_id = worker_id
            chosen.fencing_token += 1
            chosen.attempt += 1
            chosen.heartbeat_at = now
            chosen.lease_expires_at = now + timedelta(seconds=lease_ttl_s)
            chosen.updated_at = now
            return copy.deepcopy(chosen)

    async def heartbeat_subtask(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        lease_ttl_s: float = 30.0,
    ) -> bool:
        async with self._lock:
            now = utc_now()
            rec = self._tasks.get(str(_as_uuid(task_id)))
            if (
                rec is None
                or rec.status != "running"
                or rec.worker_id != worker_id
                or rec.fencing_token != fencing_token
                or (rec.lease_expires_at is not None and rec.lease_expires_at <= now)
            ):
                return False
            rec.heartbeat_at = now
            rec.lease_expires_at = now + timedelta(seconds=lease_ttl_s)
            rec.updated_at = now
            return True

    async def ack_subtask(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        result: dict[str, Any],
    ) -> SubtaskRecord:
        async with self._lock:
            rec = self._tasks.get(str(_as_uuid(task_id)))
            if (
                rec is None
                or rec.status != "running"
                or rec.worker_id != worker_id
                or rec.fencing_token != fencing_token
            ):
                raise SubtaskLeaseLostError(
                    f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                    f"cannot ack subtask {task_id!r}."
                )
            now = utc_now()
            rec.status = "success"
            rec.result = copy.deepcopy(result)
            rec.error = None
            rec.lease_expires_at = None
            rec.acked_at = now
            rec.updated_at = now
            return copy.deepcopy(rec)

    async def nack_subtask(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        error: str,
        retryable: bool = True,
        retry_policy: SubtaskRetryPolicy | None = None,
    ) -> tuple[SubtaskRecord, bool]:
        policy = retry_policy or SubtaskRetryPolicy()
        async with self._lock:
            rec = self._tasks.get(str(_as_uuid(task_id)))
            if (
                rec is None
                or rec.status != "running"
                or rec.worker_id != worker_id
                or rec.fencing_token != fencing_token
            ):
                raise SubtaskLeaseLostError(
                    f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                    f"cannot nack subtask {task_id!r}."
                )
            now = utc_now()
            if policy.should_retry(
                attempt=rec.attempt,
                max_attempts=rec.max_attempts,
                retryable=retryable,
            ):
                delay_s = policy.compute_backoff_seconds(rec.attempt)
                rec.status = "pending"
                rec.error = error
                rec.worker_id = None
                rec.heartbeat_at = None
                rec.lease_expires_at = None
                rec.available_at = now + timedelta(seconds=delay_s)
                rec.updated_at = now
                return copy.deepcopy(rec), False

            rec.status = "error"
            rec.error = error
            rec.lease_expires_at = None
            rec.updated_at = now
            return copy.deepcopy(rec), True

    async def mark_cancelled_by_worker(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        reason: str = "Cancelled by parent run.",
    ) -> SubtaskRecord:
        async with self._lock:
            rec = self._tasks.get(str(_as_uuid(task_id)))
            if rec is None:
                raise KeyError(f"Unknown subtask {task_id!r}.")
            if rec.status == "cancelled":
                return copy.deepcopy(rec)
            if (
                rec.status != "running"
                or rec.worker_id != worker_id
                or rec.fencing_token != fencing_token
            ):
                raise SubtaskLeaseLostError(
                    f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                    f"cannot cancel subtask {task_id!r}."
                )
            now = utc_now()
            rec.status = "cancelled"
            rec.error = reason
            rec.lease_expires_at = None
            rec.updated_at = now
            return copy.deepcopy(rec)

    async def release_subtask_for_shutdown(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
    ) -> bool:
        async with self._lock:
            rec = self._tasks.get(str(_as_uuid(task_id)))
            if (
                rec is None
                or rec.status != "running"
                or rec.worker_id != worker_id
                or rec.fencing_token != fencing_token
            ):
                return False
            now = utc_now()
            rec.status = "pending"
            rec.worker_id = None
            rec.heartbeat_at = None
            rec.lease_expires_at = None
            rec.available_at = now
            rec.updated_at = now
            return True

    async def reclaim_stale_subtasks(
        self,
        *,
        retry_policy: SubtaskRetryPolicy,
        stale_heartbeat_s: float | None = None,
    ) -> tuple[list[SubtaskRecord], list[SubtaskRecord]]:
        async with self._lock:
            now = utc_now()
            hb_cutoff = (
                now - timedelta(seconds=stale_heartbeat_s)
                if stale_heartbeat_s is not None
                else None
            )
            rescheduled: list[SubtaskRecord] = []
            permanently_failed: list[SubtaskRecord] = []

            for rec in self._tasks.values():
                if rec.status != "running":
                    continue
                lease_expired = (
                    rec.lease_expires_at is not None and rec.lease_expires_at <= now
                )
                hb_stale = (
                    hb_cutoff is not None
                    and rec.heartbeat_at is not None
                    and rec.heartbeat_at <= hb_cutoff
                )
                if not (lease_expired or hb_stale):
                    continue

                if retry_policy.should_retry(
                    attempt=rec.attempt,
                    max_attempts=rec.max_attempts,
                    retryable=True,
                ):
                    delay_s = retry_policy.compute_backoff_seconds(rec.attempt)
                    rec.status = "pending"
                    rec.worker_id = None
                    rec.heartbeat_at = None
                    rec.lease_expires_at = None
                    rec.available_at = now + timedelta(seconds=delay_s)
                    rec.error = "Recovered after worker lease expired; rescheduled."
                    rec.updated_at = now
                    rescheduled.append(copy.deepcopy(rec))
                else:
                    rec.status = "error"
                    rec.worker_id = None
                    rec.heartbeat_at = None
                    rec.lease_expires_at = None
                    rec.error = (
                        f"Subtask lease expired after reaching max_attempts ({rec.max_attempts})."
                    )
                    rec.updated_at = now
                    permanently_failed.append(copy.deepcopy(rec))

            return rescheduled, permanently_failed

    def _unlock_dependents_unlocked(
        self,
        parent_run_id: str,
    ) -> tuple[list[SubtaskRecord], list[SubtaskRecord]]:
        from harness.agent_server.orchestration.dependency import evaluate_blocked_subtasks

        siblings = [r for r in self._tasks.values() if r.parent_run_id == parent_run_id]
        unblocked_all: list[SubtaskRecord] = []
        failed_all: list[SubtaskRecord] = []
        now = utc_now()

        # Iterate to fixed point so transitive upstream failures cascade through multi-hop DAGs
        while True:
            ready_ids, fail_map = evaluate_blocked_subtasks(siblings)
            if not ready_ids and not fail_map:
                break
            for tid in ready_ids:
                rec = self._tasks[tid]
                rec.status = "pending"
                rec.available_at = now
                rec.updated_at = now
                unblocked_all.append(copy.deepcopy(rec))
            for tid, reason in fail_map.items():
                rec = self._tasks[tid]
                rec.status = "cancelled"
                rec.error = reason
                rec.updated_at = now
                failed_all.append(copy.deepcopy(rec))

        return unblocked_all, failed_all

    async def unlock_dependents(
        self,
        *,
        parent_run_id: str,
    ) -> tuple[list[SubtaskRecord], list[SubtaskRecord]]:
        async with self._lock:
            return self._unlock_dependents_unlocked(parent_run_id)

    async def cancel_subtasks_for_parent(
        self,
        *,
        parent_run_id: str,
        reason: str = "Parent run cancelled.",
    ) -> tuple[list[SubtaskRecord], list[str]]:
        async with self._lock:
            now = utc_now()
            cancelled: list[SubtaskRecord] = []
            running_ids: list[str] = []
            for rec in self._tasks.values():
                if rec.parent_run_id != parent_run_id:
                    continue
                if rec.status in TERMINAL_SUBTASK_STATUSES:
                    continue
                if rec.status == "running":
                    running_ids.append(str(rec.task_id))
                rec.status = "cancelled"
                rec.error = reason
                rec.lease_expires_at = None
                rec.updated_at = now
                cancelled.append(copy.deepcopy(rec))
            return cancelled, running_ids

    async def list_active_parent_run_ids(self, *, limit: int = 200) -> list[str]:
        async with self._lock:
            seen: list[str] = []
            seen_set: set[str] = set()
            for rec in self._tasks.values():
                if rec.status in ACTIVE_SUBTASK_STATUSES and rec.parent_run_id not in seen_set:
                    seen_set.add(rec.parent_run_id)
                    seen.append(rec.parent_run_id)
                    if len(seen) >= limit:
                        break
            return seen

    async def try_resume_parent_if_all_terminal(
        self,
        *,
        parent_run_id: str,
        command_builder: CommandBuilder,
        queue_store: QueueStore,
    ) -> RunRecord | None:
        async with self._resume_lock_for(parent_run_id):
            all_subtasks = await self.list_subtasks_for_parent(parent_run_id)
            subtasks = [st for st in all_subtasks if not st.input.get("detached")]
            if not subtasks:
                return None
            if any(st.status in ACTIVE_SUBTASK_STATUSES for st in subtasks):
                return None
            command = command_builder(subtasks)
            return await queue_store.requeue_waiting_parent(
                run_id=parent_run_id,
                command=command,
            )


class PostgresSubtaskStore:
    """PostgreSQL-backed durable `SubtaskStore` with SKIP LOCKED, fencing tokens, and FOR UPDATE resume."""

    def __init__(self, pool: AsyncConnectionPool[Any]) -> None:
        self._pool = pool

    async def setup(self) -> None:
        ddl = (
            _SUBTASK_DDL_PATH.read_text(encoding="utf-8")
            if _SUBTASK_DDL_PATH.is_file()
            else _FALLBACK_SUBTASK_DDL
        )
        statements = [
            stmt.strip()
            for stmt in ddl.split(";")
            if stmt.strip()
            and not all(line.strip().startswith("--") for line in stmt.strip().splitlines())
        ]
        async with self._pool.connection() as conn:
            await conn.execute("SELECT pg_advisory_lock(hashtext('harness_subtask_ddl_setup'))")
            try:
                for stmt in statements:
                    await conn.execute(stmt)
                await conn.execute(
                    "ALTER TABLE agent_subtasks ADD COLUMN IF NOT EXISTS batch_id TEXT"
                )
            finally:
                await conn.execute(
                    "SELECT pg_advisory_unlock(hashtext('harness_subtask_ddl_setup'))"
                )

    async def enqueue_batch(
        self,
        *,
        parent_run_id: str,
        parent_thread_id: str,
        specs: Sequence[SubtaskSpecInput],
        default_max_attempts: int = 3,
    ) -> list[SubtaskRecord]:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                # Lock parent run row so concurrent crash-replay enqueue calls serialize cleanly
                await conn.execute(
                    "SELECT run_id FROM agent_runs WHERE run_id = %s FOR UPDATE",
                    (parent_run_id,),
                )
                ex_cur = await conn.execute(
                    "SELECT * FROM agent_subtasks WHERE parent_run_id = %s",
                    (parent_run_id,),
                )
                existing_rows = await ex_cur.fetchall()
                existing_by_key = {
                    str(r["idempotency_key"]): _row_to_subtask(r)
                    for r in existing_rows
                }
                resolved = _resolve_batch_dependencies(
                    specs,
                    existing_by_key,
                    default_max_attempts=default_max_attempts,
                )

                ordered_keys: list[str] = []
                for tid, sub_tid, ikey, spec, dep_ids, max_att in resolved:
                    ordered_keys.append(ikey)
                    initial_status: SubtaskStatus = "blocked" if dep_ids else "pending"
                    await conn.execute(
                        """
                        INSERT INTO agent_subtasks (
                            task_id, parent_run_id, parent_thread_id, subtask_thread_id,
                            batch_id, idempotency_key, agent_type, status, depends_on, input,
                            max_attempts, available_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                        ON CONFLICT (parent_run_id, idempotency_key) DO NOTHING
                        """,
                        (
                            tid,
                            parent_run_id,
                            parent_thread_id,
                            sub_tid,
                            spec.batch_id,
                            ikey,
                            spec.agent_type,
                            initial_status,
                            _to_jsonb(dep_ids),
                            _to_jsonb(spec.input),
                            max_att,
                        ),
                    )

                await self._unlock_dependents_in_tx(conn, parent_run_id)

                all_cur = await conn.execute(
                    "SELECT * FROM agent_subtasks WHERE parent_run_id = %s",
                    (parent_run_id,),
                )
                by_key = {
                    str(r["idempotency_key"]): _row_to_subtask(r)
                    for r in await all_cur.fetchall()
                }
                return [by_key[k] for k in ordered_keys if k in by_key]

    async def get_subtask(self, task_id: UUID | str) -> SubtaskRecord | None:
        tid = _as_uuid(task_id)
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM agent_subtasks WHERE task_id = %s",
                (tid,),
            )
            row = await cur.fetchone()
            return _row_to_subtask(row) if row is not None else None

    async def list_subtasks_for_parent(self, parent_run_id: str) -> list[SubtaskRecord]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT * FROM agent_subtasks
                WHERE parent_run_id = %s
                ORDER BY created_at ASC, task_id ASC
                """,
                (parent_run_id,),
            )
            return [_row_to_subtask(r) for r in await cur.fetchall()]

    async def list_subtasks_for_thread(
        self,
        parent_thread_id: str,
        *,
        detached_only: bool = False,
    ) -> list[SubtaskRecord]:
        async with self._pool.connection() as conn:
            if detached_only:
                cur = await conn.execute(
                    """
                    SELECT * FROM agent_subtasks
                    WHERE parent_thread_id = %s
                      AND COALESCE((input->>'detached')::boolean, FALSE) = TRUE
                    ORDER BY created_at ASC, task_id ASC
                    """,
                    (parent_thread_id,),
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT * FROM agent_subtasks
                    WHERE parent_thread_id = %s
                    ORDER BY created_at ASC, task_id ASC
                    """,
                    (parent_thread_id,),
                )
            return [_row_to_subtask(r) for r in await cur.fetchall()]

    async def mark_subtask_waiting(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        interrupts: list[Any],
        partial_result: dict[str, Any] | None = None,
    ) -> SubtaskRecord:
        tid = _as_uuid(task_id)
        payload = dict(partial_result or {})
        payload["interrupts"] = interrupts
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE agent_subtasks
                SET status = 'waiting',
                    result = %s,
                    worker_id = NULL,
                    heartbeat_at = NULL,
                    lease_expires_at = NULL,
                    updated_at = NOW()
                WHERE task_id = %s
                  AND status = 'running'
                  AND worker_id = %s
                  AND fencing_token = %s
                RETURNING *
                """,
                (_to_jsonb(payload), tid, worker_id, fencing_token),
            )
            row = await cur.fetchone()
            if row is None:
                raise SubtaskLeaseLostError(
                    f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                    f"cannot mark subtask {task_id!r} waiting."
                )
            return _row_to_subtask(row)

    async def cancel_single_subtask(
        self,
        *,
        task_id: UUID | str,
        reason: str = "Cancelled by supervisor.",
    ) -> tuple[SubtaskRecord, bool]:
        tid = _as_uuid(task_id)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    "SELECT * FROM agent_subtasks WHERE task_id = %s FOR UPDATE",
                    (tid,),
                )
                row = await cur.fetchone()
                if row is None:
                    raise KeyError(f"Unknown subtask {task_id!r}.")
                if row["status"] in TERMINAL_SUBTASK_STATUSES:
                    return _row_to_subtask(row), False
                was_running = row["status"] == "running"
                upd = await conn.execute(
                    """
                    UPDATE agent_subtasks
                    SET status = 'cancelled',
                        error = %s,
                        lease_expires_at = NULL,
                        updated_at = NOW()
                    WHERE task_id = %s
                    RETURNING *
                    """,
                    (reason, tid),
                )
                updated = await upd.fetchone()
                assert updated is not None
                return _row_to_subtask(updated), was_running

    async def retry_single_subtask(
        self,
        *,
        task_id: UUID | str,
    ) -> SubtaskRecord:
        tid = _as_uuid(task_id)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    "SELECT * FROM agent_subtasks WHERE task_id = %s FOR UPDATE",
                    (tid,),
                )
                row = await cur.fetchone()
                if row is None:
                    raise KeyError(f"Unknown subtask {task_id!r}.")
                if row["status"] not in ("error", "cancelled", "waiting"):
                    raise RuntimeError(
                        f"Cannot retry subtask {task_id!r} in status {row['status']!r}."
                    )
                upd = await conn.execute(
                    """
                    UPDATE agent_subtasks
                    SET status = 'pending',
                        error = NULL,
                        worker_id = NULL,
                        heartbeat_at = NULL,
                        lease_expires_at = NULL,
                        attempt = 0,
                        available_at = NOW(),
                        updated_at = NOW()
                    WHERE task_id = %s
                    RETURNING *
                    """,
                    (tid,),
                )
                updated = await upd.fetchone()
                assert updated is not None
                return _row_to_subtask(updated)

    async def requeue_subtask_with_followup(
        self,
        *,
        task_id: UUID | str,
        message: str,
        strategy: str = "interrupt",
        base_versions: dict[str, str] | None = None,
    ) -> tuple[SubtaskRecord, bool]:
        tid = _as_uuid(task_id)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    "SELECT * FROM agent_subtasks WHERE task_id = %s FOR UPDATE",
                    (tid,),
                )
                row = await cur.fetchone()
                if row is None:
                    raise KeyError(f"Unknown subtask {task_id!r}.")
                if row["status"] == "cancelled":
                    raise RuntimeError(f"Subtask {task_id!r} was cancelled and cannot receive updates.")
                was_running = row["status"] == "running"
                inp = dict(row.get("input") or {})
                followups = list(inp.get("followup_messages") or [])
                followups.append(message.strip())
                inp["followup_messages"] = followups
                inp["delivered"] = False
                if base_versions is not None:
                    inp["base_versions"] = dict(base_versions)

                if strategy == "enqueue" and was_running:
                    upd = await conn.execute(
                        """
                        UPDATE agent_subtasks
                        SET input = %s, updated_at = NOW()
                        WHERE task_id = %s
                        RETURNING *
                        """,
                        (_to_jsonb(inp), tid),
                    )
                    updated = await upd.fetchone()
                    assert updated is not None
                    return _row_to_subtask(updated), False

                upd = await conn.execute(
                    """
                    UPDATE agent_subtasks
                    SET status = 'pending',
                        input = %s,
                        error = NULL,
                        worker_id = NULL,
                        heartbeat_at = NULL,
                        lease_expires_at = NULL,
                        attempt = GREATEST(0, attempt - 1),
                        available_at = NOW(),
                        updated_at = NOW()
                    WHERE task_id = %s
                    RETURNING *
                    """,
                    (_to_jsonb(inp), tid),
                )
                updated = await upd.fetchone()
                assert updated is not None
                return _row_to_subtask(updated), was_running

    async def retry_single_subtask(
        self,
        *,
        task_id: UUID | str,
    ) -> SubtaskRecord:
        tid = _as_uuid(task_id)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    "SELECT * FROM agent_subtasks WHERE task_id = %s FOR UPDATE",
                    (tid,),
                )
                row = await cur.fetchone()
                if row is None:
                    raise KeyError(f"Unknown subtask {task_id!r}.")
                if row["status"] not in ("error", "cancelled", "waiting"):
                    raise RuntimeError(
                        f"Cannot retry subtask {task_id!r} in status {row['status']!r}."
                    )
                upd = await conn.execute(
                    """
                    UPDATE agent_subtasks
                    SET status = 'pending',
                        error = NULL,
                        worker_id = NULL,
                        heartbeat_at = NULL,
                        lease_expires_at = NULL,
                        attempt = 0,
                        available_at = NOW(),
                        updated_at = NOW()
                    WHERE task_id = %s
                    RETURNING *
                    """,
                    (tid,),
                )
                updated = await upd.fetchone()
                assert updated is not None
                return _row_to_subtask(updated)

    async def mark_subtask_delivered(self, task_id: UUID | str) -> bool:
        tid = _as_uuid(task_id)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    "SELECT input FROM agent_subtasks WHERE task_id = %s FOR UPDATE",
                    (tid,),
                )
                row = await cur.fetchone()
                if row is None:
                    return False
                inp = dict(row.get("input") or {})
                if inp.get("delivered"):
                    return False
                inp["delivered"] = True
                await conn.execute(
                    "UPDATE agent_subtasks SET input = %s, updated_at = NOW() WHERE task_id = %s",
                    (_to_jsonb(inp), tid),
                )
                return True

    async def claim_next_subtask(
        self,
        *,
        worker_id: str,
        lease_ttl_s: float = 30.0,
        max_subagents_per_run: int = 5,
    ) -> SubtaskRecord | None:
        ttl_secs = float(max(1.0, lease_ttl_s))
        async with self._pool.connection() as conn:
            async with conn.transaction():
                # First locate a candidate parent & task respecting MAX_SUBAGENTS_PER_RUN
                cur = await conn.execute(
                    """
                    SELECT s.task_id, s.parent_run_id
                    FROM agent_subtasks s
                    WHERE s.status = 'pending'
                      AND s.available_at <= NOW()
                      AND (
                          SELECT COUNT(*)
                          FROM agent_subtasks r
                          WHERE r.parent_run_id = s.parent_run_id
                            AND r.status = 'running'
                      ) < %s
                    ORDER BY s.available_at ASC, s.created_at ASC
                    FOR UPDATE OF s SKIP LOCKED
                    LIMIT 1
                    """,
                    (max_subagents_per_run,),
                )
                candidate = await cur.fetchone()
                if candidate is None:
                    return None

                # Advisory-serialize on parent_run_id to prevent concurrent workers exceeding MAX_SUBAGENTS_PER_RUN
                await conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s))",
                    (str(candidate["parent_run_id"]),),
                )
                cnt_cur = await conn.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM agent_subtasks
                    WHERE parent_run_id = %s AND status = 'running'
                    """,
                    (candidate["parent_run_id"],),
                )
                cnt_row = await cnt_cur.fetchone()
                if cnt_row is not None and int(cnt_row["cnt"]) >= max_subagents_per_run:
                    return None

                upd = await conn.execute(
                    """
                    UPDATE agent_subtasks
                    SET status = 'running',
                        worker_id = %s,
                        fencing_token = fencing_token + 1,
                        attempt = attempt + 1,
                        heartbeat_at = NOW(),
                        lease_expires_at = NOW() + make_interval(secs => %s),
                        updated_at = NOW()
                    WHERE task_id = %s AND status = 'pending'
                    RETURNING *
                    """,
                    (worker_id, ttl_secs, candidate["task_id"]),
                )
                row = await upd.fetchone()
                return _row_to_subtask(row) if row is not None else None

    async def heartbeat_subtask(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        lease_ttl_s: float = 30.0,
    ) -> bool:
        tid = _as_uuid(task_id)
        ttl_secs = float(max(1.0, lease_ttl_s))
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE agent_subtasks
                SET heartbeat_at = NOW(),
                    lease_expires_at = NOW() + make_interval(secs => %s),
                    updated_at = NOW()
                WHERE task_id = %s
                  AND status = 'running'
                  AND worker_id = %s
                  AND fencing_token = %s
                  AND lease_expires_at > NOW()
                RETURNING task_id
                """,
                (ttl_secs, tid, worker_id, fencing_token),
            )
            return await cur.fetchone() is not None

    async def ack_subtask(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        result: dict[str, Any],
    ) -> SubtaskRecord:
        tid = _as_uuid(task_id)
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE agent_subtasks
                SET status = 'success',
                    result = %s,
                    error = NULL,
                    lease_expires_at = NULL,
                    acked_at = NOW(),
                    updated_at = NOW()
                WHERE task_id = %s
                  AND status = 'running'
                  AND worker_id = %s
                  AND fencing_token = %s
                RETURNING *
                """,
                (_to_jsonb(result), tid, worker_id, fencing_token),
            )
            row = await cur.fetchone()
            if row is None:
                raise SubtaskLeaseLostError(
                    f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                    f"cannot ack subtask {task_id!r}."
                )
            return _row_to_subtask(row)

    async def nack_subtask(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        error: str,
        retryable: bool = True,
        retry_policy: SubtaskRetryPolicy | None = None,
    ) -> tuple[SubtaskRecord, bool]:
        tid = _as_uuid(task_id)
        policy = retry_policy or SubtaskRetryPolicy()
        async with self._pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    """
                    SELECT * FROM agent_subtasks
                    WHERE task_id = %s
                      AND status = 'running'
                      AND worker_id = %s
                      AND fencing_token = %s
                    FOR UPDATE
                    """,
                    (tid, worker_id, fencing_token),
                )
                row = await cur.fetchone()
                if row is None:
                    raise SubtaskLeaseLostError(
                        f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                        f"cannot nack subtask {task_id!r}."
                    )
                attempt = int(row["attempt"])
                max_attempts = int(row["max_attempts"])

                if policy.should_retry(
                    attempt=attempt,
                    max_attempts=max_attempts,
                    retryable=retryable,
                ):
                    delay_s = float(max(0.0, policy.compute_backoff_seconds(attempt)))
                    upd = await conn.execute(
                        """
                        UPDATE agent_subtasks
                        SET status = 'pending',
                            error = %s,
                            worker_id = NULL,
                            heartbeat_at = NULL,
                            lease_expires_at = NULL,
                            available_at = NOW() + make_interval(secs => %s),
                            updated_at = NOW()
                        WHERE task_id = %s AND fencing_token = %s
                        RETURNING *
                        """,
                        (error, delay_s, tid, fencing_token),
                    )
                    updated = await upd.fetchone()
                    assert updated is not None
                    return _row_to_subtask(updated), False

                upd = await conn.execute(
                    """
                    UPDATE agent_subtasks
                    SET status = 'error',
                        error = %s,
                        lease_expires_at = NULL,
                        updated_at = NOW()
                    WHERE task_id = %s AND fencing_token = %s
                    RETURNING *
                    """,
                    (error, tid, fencing_token),
                )
                updated = await upd.fetchone()
                assert updated is not None
                return _row_to_subtask(updated), True

    async def mark_cancelled_by_worker(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
        reason: str = "Cancelled by parent run.",
    ) -> SubtaskRecord:
        tid = _as_uuid(task_id)
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE agent_subtasks
                SET status = 'cancelled',
                    error = COALESCE(error, %s),
                    lease_expires_at = NULL,
                    updated_at = NOW()
                WHERE task_id = %s
                  AND ((status = 'running' AND worker_id = %s AND fencing_token = %s)
                       OR status = 'cancelled')
                RETURNING *
                """,
                (reason, tid, worker_id, fencing_token),
            )
            row = await cur.fetchone()
            if row is None:
                raise SubtaskLeaseLostError(
                    f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                    f"cannot cancel subtask {task_id!r}."
                )
            return _row_to_subtask(row)

    async def release_subtask_for_shutdown(
        self,
        *,
        task_id: UUID | str,
        worker_id: str,
        fencing_token: int,
    ) -> bool:
        tid = _as_uuid(task_id)
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE agent_subtasks
                SET status = 'pending',
                    worker_id = NULL,
                    heartbeat_at = NULL,
                    lease_expires_at = NULL,
                    available_at = NOW(),
                    updated_at = NOW()
                WHERE task_id = %s
                  AND status = 'running'
                  AND worker_id = %s
                  AND fencing_token = %s
                RETURNING task_id
                """,
                (tid, worker_id, fencing_token),
            )
            return await cur.fetchone() is not None

    async def reclaim_stale_subtasks(
        self,
        *,
        retry_policy: SubtaskRetryPolicy,
        stale_heartbeat_s: float | None = None,
    ) -> tuple[list[SubtaskRecord], list[SubtaskRecord]]:
        rescheduled: list[SubtaskRecord] = []
        permanently_failed: list[SubtaskRecord] = []

        async with self._pool.connection() as conn:
            async with conn.transaction():
                if stale_heartbeat_s is not None:
                    cur = await conn.execute(
                        """
                        SELECT * FROM agent_subtasks
                        WHERE status = 'running'
                          AND (
                              lease_expires_at <= NOW()
                              OR (heartbeat_at IS NOT NULL AND heartbeat_at <= NOW() - make_interval(secs => %s))
                          )
                        FOR UPDATE SKIP LOCKED
                        """,
                        (float(max(1.0, stale_heartbeat_s)),),
                    )
                else:
                    cur = await conn.execute(
                        """
                        SELECT * FROM agent_subtasks
                        WHERE status = 'running' AND lease_expires_at <= NOW()
                        FOR UPDATE SKIP LOCKED
                        """
                    )
                stale_rows = await cur.fetchall()
                for row in stale_rows:
                    tid = row["task_id"]
                    attempt = int(row["attempt"])
                    max_attempts = int(row["max_attempts"])
                    if retry_policy.should_retry(
                        attempt=attempt,
                        max_attempts=max_attempts,
                        retryable=True,
                    ):
                        delay_s = float(max(0.0, retry_policy.compute_backoff_seconds(attempt)))
                        upd = await conn.execute(
                            """
                            UPDATE agent_subtasks
                            SET status = 'pending',
                                worker_id = NULL,
                                heartbeat_at = NULL,
                                lease_expires_at = NULL,
                                available_at = NOW() + make_interval(secs => %s),
                                error = 'Recovered after worker lease expired; rescheduled.',
                                updated_at = NOW()
                            WHERE task_id = %s AND status = 'running'
                            RETURNING *
                            """,
                            (delay_s, tid),
                        )
                        u = await upd.fetchone()
                        if u is not None:
                            rescheduled.append(_row_to_subtask(u))
                    else:
                        upd = await conn.execute(
                            """
                            UPDATE agent_subtasks
                            SET status = 'error',
                                worker_id = NULL,
                                heartbeat_at = NULL,
                                lease_expires_at = NULL,
                                error = %s,
                                updated_at = NOW()
                            WHERE task_id = %s AND status = 'running'
                            RETURNING *
                            """,
                            (
                                f"Subtask lease expired after reaching max_attempts ({max_attempts}).",
                                tid,
                            ),
                        )
                        u = await upd.fetchone()
                        if u is not None:
                            permanently_failed.append(_row_to_subtask(u))

        return rescheduled, permanently_failed

    async def _unlock_dependents_in_tx(
        self,
        conn: Any,
        parent_run_id: str,
    ) -> tuple[list[SubtaskRecord], list[SubtaskRecord]]:
        from harness.agent_server.orchestration.dependency import evaluate_blocked_subtasks

        unblocked_all: list[SubtaskRecord] = []
        failed_all: list[SubtaskRecord] = []

        while True:
            cur = await conn.execute(
                """
                SELECT * FROM agent_subtasks
                WHERE parent_run_id = %s
                ORDER BY created_at ASC, task_id ASC
                """,
                (parent_run_id,),
            )
            siblings = [_row_to_subtask(r) for r in await cur.fetchall()]
            ready_ids, fail_map = evaluate_blocked_subtasks(siblings)
            if not ready_ids and not fail_map:
                break

            for tid in ready_ids:
                upd = await conn.execute(
                    """
                    UPDATE agent_subtasks
                    SET status = 'pending', available_at = NOW(), updated_at = NOW()
                    WHERE task_id = %s AND status = 'blocked'
                    RETURNING *
                    """,
                    (_as_uuid(tid),),
                )
                row = await upd.fetchone()
                if row is not None:
                    unblocked_all.append(_row_to_subtask(row))

            for tid, reason in fail_map.items():
                upd = await conn.execute(
                    """
                    UPDATE agent_subtasks
                    SET status = 'cancelled', error = %s, updated_at = NOW()
                    WHERE task_id = %s AND status = 'blocked'
                    RETURNING *
                    """,
                    (reason, _as_uuid(tid)),
                )
                row = await upd.fetchone()
                if row is not None:
                    failed_all.append(_row_to_subtask(row))

        return unblocked_all, failed_all

    async def unlock_dependents(
        self,
        *,
        parent_run_id: str,
    ) -> tuple[list[SubtaskRecord], list[SubtaskRecord]]:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT run_id FROM agent_runs WHERE run_id = %s FOR UPDATE",
                    (parent_run_id,),
                )
                return await self._unlock_dependents_in_tx(conn, parent_run_id)

    async def cancel_subtasks_for_parent(
        self,
        *,
        parent_run_id: str,
        reason: str = "Parent run cancelled.",
    ) -> tuple[list[SubtaskRecord], list[str]]:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                run_cur = await conn.execute(
                    """
                    SELECT task_id FROM agent_subtasks
                    WHERE parent_run_id = %s AND status = 'running'
                    FOR UPDATE
                    """,
                    (parent_run_id,),
                )
                running_ids = [str(r["task_id"]) for r in await run_cur.fetchall()]

                upd = await conn.execute(
                    """
                    UPDATE agent_subtasks
                    SET status = 'cancelled',
                        error = %s,
                        lease_expires_at = NULL,
                        updated_at = NOW()
                    WHERE parent_run_id = %s
                      AND status IN ('blocked', 'pending', 'running')
                    RETURNING *
                    """,
                    (reason, parent_run_id),
                )
                cancelled = [_row_to_subtask(r) for r in await upd.fetchall()]
                return cancelled, running_ids

    async def list_active_parent_run_ids(self, *, limit: int = 200) -> list[str]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT DISTINCT parent_run_id
                FROM agent_subtasks
                WHERE status IN ('blocked', 'pending', 'running')
                LIMIT %s
                """,
                (limit,),
            )
            return [str(r["parent_run_id"]) for r in await cur.fetchall()]

    async def try_resume_parent_if_all_terminal(
        self,
        *,
        parent_run_id: str,
        command_builder: CommandBuilder,
        queue_store: QueueStore,
    ) -> RunRecord | None:
        del queue_store  # Executed atomically in the same Postgres transaction via FOR UPDATE!
        from harness.agent_server.queue.postgres import _row_to_run

        async with self._pool.connection() as conn:
            async with conn.transaction():
                # 1. Row-lock parent run to serialize concurrent sibling completions
                p_cur = await conn.execute(
                    "SELECT status FROM agent_runs WHERE run_id = %s FOR UPDATE",
                    (parent_run_id,),
                )
                parent_row = await p_cur.fetchone()
                if parent_row is None or parent_row["status"] != "waiting_for_subtasks":
                    return None

                # 2. Ensure any newly unblocked/cascaded DAG nodes are updated under the same lock
                await self._unlock_dependents_in_tx(conn, parent_run_id)

                # 3. Inspect all non-detached child subtasks for this parent
                s_cur = await conn.execute(
                    """
                    SELECT * FROM agent_subtasks
                    WHERE parent_run_id = %s
                    ORDER BY created_at ASC, task_id ASC
                    """,
                    (parent_run_id,),
                )
                all_subtasks = [_row_to_subtask(r) for r in await s_cur.fetchall()]
                subtasks = [st for st in all_subtasks if not st.input.get("detached")]
                if not subtasks:
                    return None
                if any(st.status in ACTIVE_SUBTASK_STATUSES for st in subtasks):
                    return None

                # 4. Atomic single-resume transition: waiting_for_subtasks -> pending
                command = command_builder(subtasks)
                upd = await conn.execute(
                    """
                    UPDATE agent_runs
                    SET status = 'pending',
                        command = %s,
                        worker_id = NULL,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        available_at = LEAST(available_at, created_at),
                        attempt = GREATEST(0, attempt - 1),
                        updated_at = NOW()
                    WHERE run_id = %s AND status = 'waiting_for_subtasks'
                    RETURNING *
                    """,
                    (_to_jsonb(command), parent_run_id),
                )
                resumed = await upd.fetchone()
                return _row_to_run(resumed) if resumed is not None else None
