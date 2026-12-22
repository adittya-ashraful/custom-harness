"""In-memory `QueueStore` implementing exact per-thread lease and fencing-token semantics."""

from __future__ import annotations

import asyncio
import copy
import uuid
from datetime import timedelta
from typing import Any

from harness.core.config import validate_safe_identifier
from harness.agent_server.queue.models import (
    TERMINAL_RUN_STATUSES,
    CronRecord,
    DurabilityMode,
    LeaseLostError,
    LeaseRecord,
    MultitaskStrategy,
    QueueConflictError,
    RunRecord,
    RunStatus,
    ThreadRecord,
    ThreadStatus,
    WorkerHeartbeat,
    utc_now,
)


_SINGLE_RESUME_PAYLOAD_KEYS = frozenset(
    {
        "action",
        "type",
        "responses",
        "decisions",
        "edited_args",
        "args",
        "reason",
        "reviewer",
        "approved",
        "value",
        "content",
        "message",
    }
)


def _extract_interrupt_ids(interrupts: list[Any] | None) -> set[str]:
    ids: set[str] = set()
    for item in interrupts or []:
        if isinstance(item, dict):
            iid = item.get("id") or item.get("interrupt_id")
            if iid:
                ids.add(str(iid))
    return ids


def _validate_strict_resume_keys(resume_val: Any, known_ids: set[str]) -> None:
    """Validate interrupt-ID map keys without rejecting valid single-interrupt JSON dicts."""
    if not known_ids or not isinstance(resume_val, dict) or not resume_val:
        return
    keys = set(resume_val.keys())
    if keys & _SINGLE_RESUME_PAYLOAD_KEYS:
        return
    looks_like_id_map = (
        len(known_ids) > 1
        or bool(keys & known_ids)
        or all(isinstance(v, dict) for v in resume_val.values())
    )
    if not looks_like_id_map:
        return
    unknown = sorted(keys - known_ids)
    if unknown:
        raise QueueConflictError(
            f"Unknown interrupt id(s) in resume payload: {unknown}. "
            f"Pending interrupt ids: {sorted(known_ids)}."
        )


class InMemoryQueueStore:
    """Asyncio-locked in-memory QueueStore mirroring Postgres lease + fencing semantics."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._threads: dict[str, ThreadRecord] = {}
        self._runs: dict[str, RunRecord] = {}
        self._leases: dict[str, LeaseRecord] = {}
        self._workers: dict[str, WorkerHeartbeat] = {}
        self._crons: dict[str, CronRecord] = {}
        self._idempotency: dict[tuple[str, str], str] = {}

    async def setup(self) -> None:
        return None

    def _reclaim_expired_unlocked(self) -> None:
        now = utc_now()
        expired_threads = [
            tid for tid, lease in self._leases.items() if lease.expires_at <= now
        ]
        for tid in expired_threads:
            lease = self._leases.pop(tid)
            run = self._runs.get(lease.run_id)
            thread = self._threads.get(tid)
            if run is not None and run.status == "running" and run.fencing_token == lease.fencing_token:
                if run.attempt < run.max_attempts:
                    run.status = "pending"
                    run.worker_id = None
                    run.lease_owner = None
                    run.lease_expires_at = None
                    run.updated_at = now
                else:
                    run.status = "error"
                    run.error = "Run lease expired after reaching max_attempts."
                    run.completed_at = now
                    run.lease_expires_at = None
                    run.updated_at = now
            if thread is not None and thread.status == "busy":
                thread.status = "idle"
                thread.updated_at = now

    async def create_thread(
        self,
        *,
        thread_id: str | None = None,
        user_id: str = "default_user",
        metadata: dict[str, Any] | None = None,
        if_exists: str = "raise",
    ) -> ThreadRecord:
        tid = validate_safe_identifier(
            thread_id or f"thr_{uuid.uuid4().hex[:16]}", "thread_id"
        )
        uid = validate_safe_identifier(user_id, "user_id")
        async with self._lock:
            existing = self._threads.get(tid)
            if existing is not None:
                if if_exists == "do_nothing":
                    return copy.deepcopy(existing)
                raise QueueConflictError(f"Thread {tid!r} already exists.")
            now = utc_now()
            rec = ThreadRecord(
                thread_id=tid,
                user_id=uid,
                status="idle",
                metadata=dict(metadata or {}),
                last_fencing_token=0,
                created_at=now,
                updated_at=now,
            )
            self._threads[tid] = rec
            return copy.deepcopy(rec)

    async def get_thread(self, thread_id: str) -> ThreadRecord | None:
        async with self._lock:
            self._reclaim_expired_unlocked()
            rec = self._threads.get(thread_id)
            return copy.deepcopy(rec) if rec is not None else None

    async def list_threads(
        self,
        *,
        user_id: str | None = None,
        limit: int = 50,
    ) -> list[ThreadRecord]:
        async with self._lock:
            self._reclaim_expired_unlocked()
            items = [
                copy.deepcopy(t)
                for t in self._threads.values()
                if user_id is None or t.user_id == user_id
            ]
            items.sort(key=lambda t: t.updated_at, reverse=True)
            return items[:limit]

    async def search_threads(
        self,
        *,
        user_id: str | None = None,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
        limit: int = 50,
    ) -> list[ThreadRecord]:
        async with self._lock:
            self._reclaim_expired_unlocked()
            results: list[ThreadRecord] = []
            for t in self._threads.values():
                if user_id is not None and t.user_id != user_id:
                    continue
                if status is not None and t.status != status:
                    continue
                if metadata:
                    if any(t.metadata.get(k) != v for k, v in metadata.items()):
                        continue
                results.append(copy.deepcopy(t))
            results.sort(key=lambda t: t.updated_at, reverse=True)
            return results[:limit]

    async def delete_thread(self, thread_id: str) -> bool:
        async with self._lock:
            if thread_id not in self._threads:
                return False
            self._threads.pop(thread_id, None)
            self._leases.pop(thread_id, None)
            to_del = [rid for rid, r in self._runs.items() if r.thread_id == thread_id]
            for rid in to_del:
                self._runs.pop(rid, None)
            idem_del = [k for k in self._idempotency if k[0] == thread_id]
            for k in idem_del:
                self._idempotency.pop(k, None)
            return True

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
        tid = validate_safe_identifier(thread_id, "thread_id")
        uid = validate_safe_identifier(user_id, "user_id")
        clean_idem = idempotency_key.strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None
        async with self._lock:
            self._reclaim_expired_unlocked()
            if clean_idem is not None:
                existing_rid = self._idempotency.get((tid, clean_idem))
                if existing_rid is not None and existing_rid in self._runs:
                    return copy.deepcopy(self._runs[existing_rid]), []

            thread = self._threads.get(tid)
            if thread is None:
                if if_not_exists == "reject":
                    raise KeyError(f"Unknown thread {tid!r}.")
                now = utc_now()
                thread = ThreadRecord(
                    thread_id=tid,
                    user_id=uid,
                    status="idle",
                    created_at=now,
                    updated_at=now,
                )
                self._threads[tid] = thread

            is_resume = (
                (isinstance(command, dict) and "resume" in command)
                or resumed_from_run_id is not None
            )
            effective_resumed_from = resumed_from_run_id

            if is_resume and strict_resume:
                if effective_resumed_from is not None:
                    source_run = self._runs.get(effective_resumed_from)
                    if source_run is None or source_run.thread_id != tid:
                        raise KeyError(
                            f"Cannot resume: run {effective_resumed_from!r} not found on thread {tid!r}."
                        )
                    if source_run.status != "interrupted":
                        raise QueueConflictError(
                            f"Cannot resume run {effective_resumed_from!r}: status is {source_run.status!r}, "
                            "expected 'interrupted'."
                        )
                else:
                    # Find latest interrupted run on thread
                    thread_runs = [
                        r for r in self._runs.values() if r.thread_id == tid
                    ]
                    thread_runs.sort(key=lambda r: r.created_at, reverse=True)
                    source_run = next((r for r in thread_runs if r.status == "interrupted"), None)
                    if source_run is None or thread.status != "interrupted":
                        raise QueueConflictError(
                            f"Cannot resume thread {tid!r}: no pending interrupt (thread status={thread.status!r})."
                        )
                    effective_resumed_from = source_run.run_id

                # Reject duplicate resume of the same interrupted run
                already_resumed = any(
                    r.resumed_from_run_id == effective_resumed_from
                    and r.status not in ("cancelled", "error")
                    for r in self._runs.values()
                )
                if already_resumed:
                    raise QueueConflictError(
                        f"Interrupted run {effective_resumed_from!r} already has an active or completed resume run."
                    )

                # Validate explicit interrupt IDs if resume payload is keyed by interrupt IDs
                known_ids = _extract_interrupt_ids(source_run.interrupts)
                if isinstance(command, dict) and "resume" in command:
                    _validate_strict_resume_keys(command.get("resume"), known_ids)

            active_runs = [
                r
                for r in self._runs.values()
                if r.thread_id == tid and r.status in ("pending", "running", "waiting_for_subtasks")
            ]
            cancel_signal_ids: list[str] = []
            run_config = copy.deepcopy(config or {})
            if active_runs:
                if multitask_strategy == "reject":
                    raise QueueConflictError(
                        f"Thread {tid!r} already has an active run ({active_runs[0].run_id}) "
                        "and multitask_strategy='reject'."
                    )
                if multitask_strategy in ("interrupt", "rollback"):
                    now_c = utc_now()
                    reason_msg = (
                        "Rolled back by newer run on same thread."
                        if multitask_strategy == "rollback"
                        else "Interrupted by newer run on same thread."
                    )
                    rolled_back_ids: list[str] = []
                    for ar in active_runs:
                        rolled_back_ids.append(ar.run_id)
                        if ar.status == "pending":
                            ar.status = "cancelled"
                            ar.error = reason_msg
                            ar.completed_at = now_c
                            ar.updated_at = now_c
                        elif ar.status == "waiting_for_subtasks":
                            ar.status = "cancelled"
                            ar.error = reason_msg
                            ar.completed_at = now_c
                            ar.updated_at = now_c
                            cancel_signal_ids.append(ar.run_id)
                        elif ar.status == "running":
                            ar.cancel_requested = True
                            ar.updated_at = now_c
                            cancel_signal_ids.append(ar.run_id)
                    if multitask_strategy == "rollback":
                        run_config["rollback_run_ids"] = rolled_back_ids

            now = utc_now()
            run_id = f"run_{uuid.uuid4().hex[:16]}"
            run = RunRecord(
                run_id=run_id,
                thread_id=tid,
                user_id=uid,
                graph_id=graph_id,
                status="pending",
                input=copy.deepcopy(input_data) if input_data is not None else None,
                command=copy.deepcopy(command) if command is not None else None,
                config=run_config,
                multitask_strategy=multitask_strategy,
                durability=durability,
                resumed_from_run_id=effective_resumed_from,
                attempt=0,
                max_attempts=max(1, max_attempts),
                available_at=now + timedelta(seconds=max(0.0, after_seconds)),
                webhook_url=webhook_url,
                idempotency_key=clean_idem,
                created_at=now,
                updated_at=now,
            )
            self._runs[run_id] = run
            if clean_idem is not None:
                self._idempotency[(tid, clean_idem)] = run_id
            thread.updated_at = now
            return copy.deepcopy(run), cancel_signal_ids

    async def get_run(self, run_id: str, *, thread_id: str | None = None) -> RunRecord | None:
        async with self._lock:
            self._reclaim_expired_unlocked()
            rec = self._runs.get(run_id)
            if rec is None:
                return None
            if thread_id is not None and rec.thread_id != thread_id:
                return None
            return copy.deepcopy(rec)

    async def list_runs(
        self,
        thread_id: str,
        *,
        limit: int = 50,
    ) -> list[RunRecord]:
        async with self._lock:
            self._reclaim_expired_unlocked()
            items = [
                copy.deepcopy(r) for r in self._runs.values() if r.thread_id == thread_id
            ]
            items.sort(key=lambda r: r.created_at, reverse=True)
            return items[:limit]

    async def claim_next_run(
        self,
        *,
        worker_id: str,
        lease_ttl_s: float = 30.0,
    ) -> RunRecord | None:
        async with self._lock:
            self._reclaim_expired_unlocked()
            now = utc_now()
            waiting_threads = {
                r.thread_id
                for r in self._runs.values()
                if r.status == "waiting_for_subtasks"
            }
            candidates = [
                r
                for r in self._runs.values()
                if r.status == "pending"
                and r.available_at <= now
                and r.thread_id not in self._leases
                and r.thread_id not in waiting_threads
            ]
            if not candidates:
                return None
            candidates.sort(key=lambda r: (r.available_at, r.created_at))
            chosen = candidates[0]
            thread = self._threads[chosen.thread_id]
            thread.last_fencing_token += 1
            token = thread.last_fencing_token
            expires = now + timedelta(seconds=lease_ttl_s)

            chosen.status = "running"
            chosen.worker_id = worker_id
            chosen.lease_owner = worker_id
            chosen.fencing_token = token
            chosen.lease_expires_at = expires
            chosen.attempt += 1
            chosen.started_at = now
            chosen.updated_at = now

            thread.status = "busy"
            thread.updated_at = now

            self._leases[chosen.thread_id] = LeaseRecord(
                thread_id=chosen.thread_id,
                run_id=chosen.run_id,
                worker_id=worker_id,
                fencing_token=token,
                acquired_at=now,
                expires_at=expires,
            )
            return copy.deepcopy(chosen)

    async def renew_lease(
        self,
        *,
        run_id: str,
        thread_id: str,
        worker_id: str,
        fencing_token: int,
        lease_ttl_s: float = 30.0,
    ) -> bool:
        async with self._lock:
            self._reclaim_expired_unlocked()
            lease = self._leases.get(thread_id)
            run = self._runs.get(run_id)
            if (
                lease is None
                or run is None
                or lease.run_id != run_id
                or lease.worker_id != worker_id
                or lease.fencing_token != fencing_token
                or run.status != "running"
                or run.worker_id != worker_id
                or run.fencing_token != fencing_token
            ):
                return False
            now = utc_now()
            new_exp = now + timedelta(seconds=lease_ttl_s)
            lease.expires_at = new_exp
            run.lease_expires_at = new_exp
            run.updated_at = now
            return True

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
        async with self._lock:
            self._reclaim_expired_unlocked()
            run = self._runs.get(run_id)
            lease = self._leases.get(thread_id)
            if (
                run is None
                or run.status != "running"
                or run.worker_id != worker_id
                or run.fencing_token != fencing_token
                or lease is None
                or lease.run_id != run_id
                or lease.worker_id != worker_id
                or lease.fencing_token != fencing_token
            ):
                raise LeaseLostError(
                    f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                    f"lost ownership of run {run_id!r} on thread {thread_id!r}."
                )

            now = utc_now()
            run.status = status
            run.result = copy.deepcopy(result) if result is not None else None
            run.interrupts = copy.deepcopy(interrupts) if interrupts is not None else None
            run.error = error
            run.completed_at = now
            run.lease_expires_at = None
            run.updated_at = now

            self._leases.pop(thread_id, None)

            thread = self._threads.get(thread_id)
            if thread is not None:
                new_t_status: ThreadStatus = (
                    "interrupted"
                    if status == "interrupted"
                    else ("error" if status in ("error", "timeout") else "idle")
                )
                thread.status = new_t_status
                thread.updated_at = now

            return copy.deepcopy(run)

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
        async with self._lock:
            self._reclaim_expired_unlocked()
            run = self._runs.get(run_id)
            lease = self._leases.get(thread_id)
            if (
                run is None
                or run.status != "running"
                or run.worker_id != worker_id
                or run.fencing_token != fencing_token
                or lease is None
                or lease.run_id != run_id
                or lease.worker_id != worker_id
                or lease.fencing_token != fencing_token
            ):
                raise LeaseLostError(
                    f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                    f"lost ownership while retrying run {run_id!r} on thread {thread_id!r}."
                )
            now = utc_now()
            run.status = "pending"
            run.error = error
            run.worker_id = None
            run.lease_owner = None
            run.lease_expires_at = None
            run.available_at = now + timedelta(seconds=max(0.0, delay_s))
            run.updated_at = now
            self._leases.pop(thread_id, None)
            thread = self._threads.get(thread_id)
            if thread is not None and thread.status == "busy":
                thread.status = "idle"
                thread.updated_at = now
            return copy.deepcopy(run)

    async def park_run_for_subtasks(
        self,
        *,
        run_id: str,
        thread_id: str,
        worker_id: str,
        fencing_token: int,
    ) -> RunRecord:
        async with self._lock:
            self._reclaim_expired_unlocked()
            run = self._runs.get(run_id)
            lease = self._leases.get(thread_id)
            if (
                run is None
                or run.status != "running"
                or run.worker_id != worker_id
                or run.fencing_token != fencing_token
                or lease is None
                or lease.run_id != run_id
                or lease.worker_id != worker_id
                or lease.fencing_token != fencing_token
            ):
                raise LeaseLostError(
                    f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                    f"lost ownership while parking run {run_id!r} for subtasks."
                )

            now = utc_now()
            run.status = "waiting_for_subtasks"
            run.worker_id = None
            run.lease_owner = None
            run.lease_expires_at = None
            run.updated_at = now

            self._leases.pop(thread_id, None)

            thread = self._threads.get(thread_id)
            if thread is not None:
                thread.status = "waiting"
                thread.updated_at = now

            return copy.deepcopy(run)

    async def requeue_waiting_parent(
        self,
        *,
        run_id: str,
        command: dict[str, Any],
    ) -> RunRecord | None:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None or run.status != "waiting_for_subtasks":
                return None
            now = utc_now()
            run.status = "pending"
            run.command = copy.deepcopy(command)
            run.worker_id = None
            run.lease_owner = None
            run.lease_expires_at = None
            # Preserve original queue priority so resuming parent beats newer queued runs on this thread
            run.available_at = min(run.available_at, run.created_at)
            # Clean subtask-wave handoff should not consume retry attempts
            run.attempt = max(0, run.attempt - 1)
            run.updated_at = now
            return copy.deepcopy(run)

    async def release_lease(
        self,
        *,
        thread_id: str,
        run_id: str,
        worker_id: str,
        fencing_token: int,
        requeue_if_running: bool = False,
    ) -> bool:
        async with self._lock:
            lease = self._leases.get(thread_id)
            if (
                lease is None
                or lease.run_id != run_id
                or lease.worker_id != worker_id
                or lease.fencing_token != fencing_token
            ):
                return False

            self._leases.pop(thread_id, None)
            now = utc_now()
            run = self._runs.get(run_id)
            if (
                requeue_if_running
                and run is not None
                and run.status == "running"
                and run.worker_id == worker_id
                and run.fencing_token == fencing_token
            ):
                run.status = "pending"
                run.worker_id = None
                run.lease_owner = None
                run.lease_expires_at = None
                run.updated_at = now

            thread = self._threads.get(thread_id)
            if thread is not None and thread.status == "busy":
                thread.status = "idle"
                thread.updated_at = now
            return True

    async def request_cancel(
        self,
        *,
        run_id: str,
        thread_id: str | None = None,
    ) -> tuple[RunRecord, bool]:
        async with self._lock:
            self._reclaim_expired_unlocked()
            run = self._runs.get(run_id)
            if run is None or (thread_id is not None and run.thread_id != thread_id):
                raise KeyError(f"Unknown run {run_id!r}.")
            if run.status in TERMINAL_RUN_STATUSES:
                return copy.deepcopy(run), False
            if run.status in ("pending", "waiting_for_subtasks"):
                now = utc_now()
                was_waiting = run.status == "waiting_for_subtasks"
                run.status = "cancelled"
                run.error = (
                    "Cancelled while waiting for subtasks."
                    if was_waiting
                    else "Cancelled before execution started."
                )
                run.completed_at = now
                run.updated_at = now
                thread = self._threads.get(run.thread_id)
                has_other_active = (
                    run.thread_id in self._leases
                    or any(
                        other.run_id != run.run_id
                        and other.thread_id == run.thread_id
                        and other.status in ("running", "waiting_for_subtasks")
                        for other in self._runs.values()
                    )
                )
                if thread is not None and not has_other_active and thread.status in ("busy", "waiting"):
                    thread.status = "idle"
                    thread.updated_at = now
                return copy.deepcopy(run), False
            # status == "running": persist durable cancel_requested flag + signal worker
            run.cancel_requested = True
            run.updated_at = utc_now()
            return copy.deepcopy(run), True

    async def heartbeat_worker(
        self,
        *,
        worker_id: str,
        hostname: str,
        max_jobs: int,
        active_jobs: int,
    ) -> WorkerHeartbeat:
        async with self._lock:
            now = utc_now()
            existing = self._workers.get(worker_id)
            started_at = existing.started_at if existing is not None else now
            hb = WorkerHeartbeat(
                worker_id=worker_id,
                hostname=hostname,
                max_jobs=max_jobs,
                active_jobs=active_jobs,
                started_at=started_at,
                last_heartbeat_at=now,
            )
            self._workers[worker_id] = hb
            return copy.deepcopy(hb)

    async def remove_worker(self, worker_id: str) -> None:
        async with self._lock:
            self._workers.pop(worker_id, None)

    async def list_active_workers(self, *, stale_after_s: float = 45.0) -> list[WorkerHeartbeat]:
        async with self._lock:
            cutoff = utc_now() - timedelta(seconds=stale_after_s)
            return [
                copy.deepcopy(w)
                for w in self._workers.values()
                if w.last_heartbeat_at >= cutoff
            ]

    async def list_waiting_parent_run_ids(self, *, limit: int = 200) -> list[str]:
        async with self._lock:
            waiting = [
                r for r in self._runs.values() if r.status == "waiting_for_subtasks"
            ]
            waiting.sort(key=lambda r: r.updated_at)
            return [r.run_id for r in waiting[:limit]]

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
        uid = validate_safe_identifier(user_id, "user_id")
        tid = validate_safe_identifier(thread_id, "thread_id") if thread_id else None
        async with self._lock:
            now = utc_now()
            cid = f"cron_{uuid.uuid4().hex[:16]}"
            rec = CronRecord(
                cron_id=cid,
                thread_id=tid,
                user_id=uid,
                graph_id=graph_id,
                schedule=schedule,
                input=copy.deepcopy(input_data or {}),
                config=copy.deepcopy(config or {}),
                webhook_url=webhook_url,
                enabled=True,
                next_run_at=next_run_at or now,
                created_at=now,
                updated_at=now,
            )
            self._crons[cid] = rec
            return copy.deepcopy(rec)

    async def get_cron(self, cron_id: str) -> CronRecord | None:
        async with self._lock:
            rec = self._crons.get(cron_id)
            return copy.deepcopy(rec) if rec is not None else None

    async def list_crons(
        self,
        *,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[CronRecord]:
        async with self._lock:
            items = [
                copy.deepcopy(c)
                for c in self._crons.values()
                if user_id is None or c.user_id == user_id
            ]
            items.sort(key=lambda c: c.created_at, reverse=True)
            return items[:limit]

    async def delete_cron(self, cron_id: str) -> bool:
        async with self._lock:
            return self._crons.pop(cron_id, None) is not None

    async def claim_due_crons(
        self,
        *,
        next_run_fn: Any,
        limit: int = 20,
    ) -> list[CronRecord]:
        async with self._lock:
            now = utc_now()
            due = [
                c
                for c in self._crons.values()
                if c.enabled and c.next_run_at <= now
            ]
            due.sort(key=lambda c: c.next_run_at)
            claimed: list[CronRecord] = []
            for c in due[:limit]:
                c.last_run_at = now
                c.next_run_at = next_run_fn(c.schedule, now)
                c.updated_at = now
                claimed.append(copy.deepcopy(c))
            return claimed
