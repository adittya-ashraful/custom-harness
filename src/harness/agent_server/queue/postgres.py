"""Durable PostgreSQL `QueueStore` with atomic SKIP LOCKED claims and monotonic fencing tokens."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from harness.agent_server.queue.models import (
    TERMINAL_RUN_STATUSES,
    CronRecord,
    DurabilityMode,
    LeaseLostError,
    MultitaskStrategy,
    QueueConflictError,
    RunRecord,
    RunStatus,
    ThreadRecord,
    ThreadStatus,
    WorkerHeartbeat,
)
from harness.core.config import validate_safe_identifier

_SCHEMA_DDL_PATH = (
    Path(__file__).resolve().parents[4] / "migrations" / "001_agent_server_queue.sql"
)

_FALLBACK_DDL = """
CREATE TABLE IF NOT EXISTS agent_threads (
    thread_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default_user',
    status TEXT NOT NULL DEFAULT 'idle',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    last_fencing_token BIGINT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_agent_threads_user_updated
    ON agent_threads (user_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL DEFAULT 'default_user',
    graph_id TEXT NOT NULL DEFAULT 'orchestrator',
    status TEXT NOT NULL DEFAULT 'pending',
    input JSONB,
    command JSONB,
    config JSONB NOT NULL DEFAULT '{}'::jsonb,
    multitask_strategy TEXT NOT NULL DEFAULT 'enqueue',
    durability TEXT NOT NULL DEFAULT 'async',
    resumed_from_run_id TEXT,
    attempt INT NOT NULL DEFAULT 0,
    max_attempts INT NOT NULL DEFAULT 3,
    available_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    worker_id TEXT,
    lease_owner TEXT,
    fencing_token BIGINT NOT NULL DEFAULT 0,
    lease_expires_at TIMESTAMPTZ,
    result JSONB,
    interrupts JSONB,
    error TEXT,
    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_agent_runs_claim
    ON agent_runs (status, available_at ASC, created_at ASC)
    WHERE status = 'pending';
CREATE INDEX IF NOT EXISTS idx_agent_runs_thread_created
    ON agent_runs (thread_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_agent_runs_resumed_from
    ON agent_runs (resumed_from_run_id)
    WHERE resumed_from_run_id IS NOT NULL;
CREATE TABLE IF NOT EXISTS agent_thread_leases (
    thread_id TEXT PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    run_id TEXT NOT NULL UNIQUE REFERENCES agent_runs(run_id) ON DELETE CASCADE,
    worker_id TEXT NOT NULL,
    fencing_token BIGINT NOT NULL,
    acquired_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_thread_leases_expires
    ON agent_thread_leases (expires_at ASC);
CREATE TABLE IF NOT EXISTS agent_workers (
    worker_id TEXT PRIMARY KEY,
    hostname TEXT NOT NULL,
    max_jobs INT NOT NULL DEFAULT 10,
    active_jobs INT NOT NULL DEFAULT 0,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_heartbeat_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def _row_to_thread(row: dict[str, Any]) -> ThreadRecord:
    return ThreadRecord(
        thread_id=str(row["thread_id"]),
        user_id=str(row["user_id"]),
        status=row["status"],
        metadata=dict(row.get("metadata") or {}),
        last_fencing_token=int(row.get("last_fencing_token") or 0),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_run(row: dict[str, Any]) -> RunRecord:
    return RunRecord(
        run_id=str(row["run_id"]),
        thread_id=str(row["thread_id"]),
        user_id=str(row["user_id"]),
        graph_id=str(row.get("graph_id") or "orchestrator"),
        status=row["status"],
        input=row.get("input"),
        command=row.get("command"),
        config=dict(row.get("config") or {}),
        multitask_strategy=row.get("multitask_strategy") or "enqueue",
        durability=row.get("durability") or "async",
        parent_run_id=row.get("parent_run_id"),
        resumed_from_run_id=row.get("resumed_from_run_id"),
        attempt=int(row.get("attempt") or 0),
        max_attempts=int(row.get("max_attempts") or 3),
        available_at=row["available_at"],
        worker_id=row.get("worker_id"),
        lease_owner=row.get("lease_owner"),
        fencing_token=int(row.get("fencing_token") or 0),
        lease_expires_at=row.get("lease_expires_at"),
        result=row.get("result"),
        interrupts=row.get("interrupts"),
        error=row.get("error"),
        cancel_requested=bool(row.get("cancel_requested") or False),
        webhook_url=row.get("webhook_url"),
        idempotency_key=row.get("idempotency_key"),
        created_at=row["created_at"],
        started_at=row.get("started_at"),
        completed_at=row.get("completed_at"),
        updated_at=row["updated_at"],
    )


def _row_to_cron(row: dict[str, Any]) -> CronRecord:
    return CronRecord(
        cron_id=str(row["cron_id"]),
        thread_id=row.get("thread_id"),
        user_id=str(row.get("user_id") or "default_user"),
        graph_id=str(row.get("graph_id") or "orchestrator"),
        schedule=str(row["schedule"]),
        input=dict(row.get("input") or {}),
        config=dict(row.get("config") or {}),
        webhook_url=row.get("webhook_url"),
        enabled=bool(row.get("enabled", True)),
        last_run_at=row.get("last_run_at"),
        next_run_at=row["next_run_at"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_worker(row: dict[str, Any]) -> WorkerHeartbeat:
    return WorkerHeartbeat(
        worker_id=str(row["worker_id"]),
        hostname=str(row["hostname"]),
        max_jobs=int(row["max_jobs"]),
        active_jobs=int(row["active_jobs"]),
        started_at=row["started_at"],
        last_heartbeat_at=row["last_heartbeat_at"],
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


class _LeaseRaceRollback(Exception):
    """Internal control-flow exception rolling back a savepoint on lease race."""


def _to_jsonb(value: Any) -> Jsonb | None:
    if value is None:
        return None
    # Round-trip through safe default=str so non-JSON objects never fail inserts
    safe = json.loads(json.dumps(value, default=str))
    return Jsonb(safe)


class PostgresQueueStore:
    """PostgreSQL-backed durable QueueStore enforcing per-thread leases and fencing tokens."""

    def __init__(self, pool: AsyncConnectionPool[Any]) -> None:
        self._pool = pool

    async def setup(self) -> None:
        ddl = (
            _SCHEMA_DDL_PATH.read_text(encoding="utf-8")
            if _SCHEMA_DDL_PATH.is_file()
            else _FALLBACK_DDL
        )
        statements = [
            stmt.strip()
            for stmt in ddl.split(";")
            if stmt.strip() and not all(line.strip().startswith("--") for line in stmt.strip().splitlines())
        ]
        async with self._pool.connection() as conn:
            await conn.execute("SELECT pg_advisory_lock(hashtext('harness_queue_ddl_setup'))")
            try:
                for stmt in statements:
                    await conn.execute(stmt)
                await conn.execute(
                    "ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS cancel_requested BOOLEAN NOT NULL DEFAULT FALSE"
                )
                await conn.execute(
                    "ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS webhook_url TEXT"
                )
                await conn.execute(
                    "ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS idempotency_key TEXT"
                )
                await conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS uq_agent_runs_thread_idempotency
                        ON agent_runs (thread_id, idempotency_key)
                        WHERE idempotency_key IS NOT NULL
                    """
                )
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS agent_crons (
                        cron_id TEXT PRIMARY KEY,
                        thread_id TEXT,
                        user_id TEXT NOT NULL DEFAULT 'default_user',
                        graph_id TEXT NOT NULL DEFAULT 'orchestrator',
                        schedule TEXT NOT NULL,
                        input JSONB NOT NULL DEFAULT '{}'::jsonb,
                        config JSONB NOT NULL DEFAULT '{}'::jsonb,
                        webhook_url TEXT,
                        enabled BOOLEAN NOT NULL DEFAULT TRUE,
                        last_run_at TIMESTAMPTZ,
                        next_run_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
                await conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_agent_crons_due
                        ON agent_crons (enabled, next_run_at ASC)
                        WHERE enabled = TRUE
                    """
                )
            finally:
                await conn.execute(
                    "SELECT pg_advisory_unlock(hashtext('harness_queue_ddl_setup'))"
                )

    async def _reclaim_expired_in_tx(self, conn: Any) -> None:
        """Reclaim expired thread leases inside an active transaction."""
        cur = await conn.execute(
            """
            DELETE FROM agent_thread_leases
            WHERE expires_at <= NOW()
            RETURNING thread_id, run_id, fencing_token
            """
        )
        expired_rows = await cur.fetchall()
        for row in expired_rows:
            tid = row["thread_id"]
            rid = row["run_id"]
            token = int(row["fencing_token"])
            await conn.execute(
                """
                UPDATE agent_runs
                SET
                    status = CASE WHEN attempt < max_attempts THEN 'pending' ELSE 'error' END,
                    worker_id = CASE WHEN attempt < max_attempts THEN NULL ELSE worker_id END,
                    lease_owner = CASE WHEN attempt < max_attempts THEN NULL ELSE lease_owner END,
                    lease_expires_at = NULL,
                    error = CASE
                        WHEN attempt < max_attempts THEN error
                        ELSE 'Run lease expired after reaching max_attempts.'
                    END,
                    completed_at = CASE WHEN attempt < max_attempts THEN NULL ELSE NOW() END,
                    updated_at = NOW()
                WHERE run_id = %s AND status = 'running' AND fencing_token = %s
                """,
                (rid, token),
            )
            await conn.execute(
                """
                UPDATE agent_threads
                SET status = 'idle', updated_at = NOW()
                WHERE thread_id = %s AND status = 'busy'
                """,
                (tid,),
            )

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
        async with self._pool.connection() as conn:
            async with conn.transaction():
                if if_exists == "do_nothing":
                    await conn.execute(
                        """
                        INSERT INTO agent_threads (thread_id, user_id, metadata)
                        VALUES (%s, %s, %s)
                        ON CONFLICT (thread_id) DO NOTHING
                        """,
                        (tid, uid, _to_jsonb(metadata or {})),
                    )
                    cur = await conn.execute(
                        "SELECT * FROM agent_threads WHERE thread_id = %s",
                        (tid,),
                    )
                    row = await cur.fetchone()
                    assert row is not None
                    return _row_to_thread(row)

                cur = await conn.execute(
                    """
                    INSERT INTO agent_threads (thread_id, user_id, metadata)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (thread_id) DO NOTHING
                    RETURNING *
                    """,
                    (tid, uid, _to_jsonb(metadata or {})),
                )
                row = await cur.fetchone()
                if row is None:
                    raise QueueConflictError(f"Thread {tid!r} already exists.")
                return _row_to_thread(row)

    async def get_thread(self, thread_id: str) -> ThreadRecord | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM agent_threads WHERE thread_id = %s",
                (thread_id,),
            )
            row = await cur.fetchone()
            return _row_to_thread(row) if row is not None else None

    async def list_threads(
        self,
        *,
        user_id: str | None = None,
        limit: int = 50,
    ) -> list[ThreadRecord]:
        async with self._pool.connection() as conn:
            if user_id is not None:
                cur = await conn.execute(
                    """
                    SELECT * FROM agent_threads
                    WHERE user_id = %s
                    ORDER BY updated_at DESC
                    LIMIT %s
                    """,
                    (user_id, limit),
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT * FROM agent_threads
                    ORDER BY updated_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
            rows = await cur.fetchall()
            return [_row_to_thread(r) for r in rows]

    async def search_threads(
        self,
        *,
        user_id: str | None = None,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
        limit: int = 50,
    ) -> list[ThreadRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if user_id is not None:
            clauses.append("user_id = %s")
            params.append(user_id)
        if status is not None:
            clauses.append("status = %s")
            params.append(status)
        if metadata:
            clauses.append("metadata @> %s::jsonb")
            params.append(json.dumps(metadata, default=str))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT * FROM agent_threads {where} ORDER BY updated_at DESC LIMIT %s",
                tuple(params),
            )
            return [_row_to_thread(r) for r in await cur.fetchall()]

    async def delete_thread(self, thread_id: str) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM agent_threads WHERE thread_id = %s RETURNING thread_id",
                (thread_id,),
            )
            return await cur.fetchone() is not None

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
        run_id = f"run_{uuid.uuid4().hex[:16]}"
        delay_secs = float(max(0.0, after_seconds))
        clean_idem = idempotency_key.strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None

        async with self._pool.connection() as conn:
            async with conn.transaction():
                await self._reclaim_expired_in_tx(conn)

                # Lock thread row (or create if permitted) to serialize multitask & resume checks
                cur = await conn.execute(
                    "SELECT * FROM agent_threads WHERE thread_id = %s FOR UPDATE",
                    (tid,),
                )
                thread_row = await cur.fetchone()
                if thread_row is None:
                    if if_not_exists == "reject":
                        raise KeyError(f"Unknown thread {tid!r}.")
                    cur = await conn.execute(
                        """
                        INSERT INTO agent_threads (thread_id, user_id)
                        VALUES (%s, %s)
                        RETURNING *
                        """,
                        (tid, uid),
                    )
                    thread_row = await cur.fetchone()
                    assert thread_row is not None

                if clean_idem is not None:
                    idem_cur = await conn.execute(
                        "SELECT * FROM agent_runs WHERE thread_id = %s AND idempotency_key = %s LIMIT 1",
                        (tid, clean_idem),
                    )
                    existing_idem = await idem_cur.fetchone()
                    if existing_idem is not None:
                        return _row_to_run(existing_idem), []

                is_resume = (
                    (isinstance(command, dict) and "resume" in command)
                    or resumed_from_run_id is not None
                )
                effective_resumed_from = resumed_from_run_id

                if is_resume and strict_resume:
                    if effective_resumed_from is not None:
                        rcur = await conn.execute(
                            "SELECT * FROM agent_runs WHERE run_id = %s AND thread_id = %s",
                            (effective_resumed_from, tid),
                        )
                        src_row = await rcur.fetchone()
                        if src_row is None:
                            raise KeyError(
                                f"Cannot resume: run {effective_resumed_from!r} not found on thread {tid!r}."
                            )
                        if src_row["status"] != "interrupted":
                            raise QueueConflictError(
                                f"Cannot resume run {effective_resumed_from!r}: status is "
                                f"{src_row['status']!r}, expected 'interrupted'."
                            )
                    else:
                        rcur = await conn.execute(
                            """
                            SELECT * FROM agent_runs
                            WHERE thread_id = %s AND status = 'interrupted'
                            ORDER BY created_at DESC
                            LIMIT 1
                            """,
                            (tid,),
                        )
                        src_row = await rcur.fetchone()
                        if src_row is None or thread_row["status"] != "interrupted":
                            raise QueueConflictError(
                                f"Cannot resume thread {tid!r}: no pending interrupt "
                                f"(thread status={thread_row['status']!r})."
                            )
                        effective_resumed_from = str(src_row["run_id"])

                    dup_cur = await conn.execute(
                        """
                        SELECT run_id FROM agent_runs
                        WHERE resumed_from_run_id = %s
                          AND status NOT IN ('cancelled', 'error')
                        LIMIT 1
                        """,
                        (effective_resumed_from,),
                    )
                    if await dup_cur.fetchone() is not None:
                        raise QueueConflictError(
                            f"Interrupted run {effective_resumed_from!r} already has an active or completed resume run."
                        )

                    known_ids = _extract_interrupt_ids(src_row.get("interrupts"))
                    if isinstance(command, dict) and "resume" in command:
                        _validate_strict_resume_keys(command.get("resume"), known_ids)

                act_cur = await conn.execute(
                    """
                    SELECT run_id, status FROM agent_runs
                    WHERE thread_id = %s AND status IN ('pending', 'running', 'waiting_for_subtasks')
                    ORDER BY created_at ASC
                    """,
                    (tid,),
                )
                active_rows = await act_cur.fetchall()
                cancel_signal_ids: list[str] = []
                run_config = dict(config or {})
                if active_rows:
                    if multitask_strategy == "reject":
                        raise QueueConflictError(
                            f"Thread {tid!r} already has an active run ({active_rows[0]['run_id']}) "
                            "and multitask_strategy='reject'."
                        )
                    if multitask_strategy in ("interrupt", "rollback"):
                        reason_msg = (
                            "Rolled back by newer run on same thread."
                            if multitask_strategy == "rollback"
                            else "Interrupted by newer run on same thread."
                        )
                        rolled_back_ids: list[str] = []
                        for ar in active_rows:
                            rolled_back_ids.append(str(ar["run_id"]))
                            if ar["status"] in ("pending", "waiting_for_subtasks"):
                                await conn.execute(
                                    """
                                    UPDATE agent_runs
                                    SET status = 'cancelled',
                                        error = %s,
                                        completed_at = NOW(),
                                        updated_at = NOW()
                                    WHERE run_id = %s AND status IN ('pending', 'waiting_for_subtasks')
                                    """,
                                    (reason_msg, ar["run_id"]),
                                )
                                if ar["status"] == "waiting_for_subtasks":
                                    cancel_signal_ids.append(str(ar["run_id"]))
                            elif ar["status"] == "running":
                                await conn.execute(
                                    """
                                    UPDATE agent_runs
                                    SET cancel_requested = TRUE, updated_at = NOW()
                                    WHERE run_id = %s AND status = 'running'
                                    """,
                                    (ar["run_id"],),
                                )
                                cancel_signal_ids.append(str(ar["run_id"]))
                        if multitask_strategy == "rollback":
                            run_config["rollback_run_ids"] = rolled_back_ids

                ins_cur = await conn.execute(
                    """
                    INSERT INTO agent_runs (
                        run_id, thread_id, user_id, graph_id, status,
                        input, command, config, multitask_strategy, durability,
                        resumed_from_run_id, max_attempts, available_at,
                        webhook_url, idempotency_key
                    )
                    VALUES (
                        %s, %s, %s, %s, 'pending', %s, %s, %s, %s, %s, %s, %s,
                        NOW() + make_interval(secs => %s), %s, %s
                    )
                    RETURNING *
                    """,
                    (
                        run_id,
                        tid,
                        uid,
                        graph_id,
                        _to_jsonb(input_data),
                        _to_jsonb(command),
                        _to_jsonb(run_config),
                        multitask_strategy,
                        durability,
                        effective_resumed_from,
                        max(1, max_attempts),
                        delay_secs,
                        webhook_url,
                        clean_idem,
                    ),
                )
                created = await ins_cur.fetchone()
                assert created is not None
                await conn.execute(
                    "UPDATE agent_threads SET updated_at = NOW() WHERE thread_id = %s",
                    (tid,),
                )
                return _row_to_run(created), cancel_signal_ids

    async def get_run(self, run_id: str, *, thread_id: str | None = None) -> RunRecord | None:
        async with self._pool.connection() as conn:
            if thread_id is not None:
                cur = await conn.execute(
                    "SELECT * FROM agent_runs WHERE run_id = %s AND thread_id = %s",
                    (run_id, thread_id),
                )
            else:
                cur = await conn.execute(
                    "SELECT * FROM agent_runs WHERE run_id = %s",
                    (run_id,),
                )
            row = await cur.fetchone()
            return _row_to_run(row) if row is not None else None

    async def list_runs(
        self,
        thread_id: str,
        *,
        limit: int = 50,
    ) -> list[RunRecord]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT * FROM agent_runs
                WHERE thread_id = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (thread_id, limit),
            )
            rows = await cur.fetchall()
            return [_row_to_run(r) for r in rows]

    async def claim_next_run(
        self,
        *,
        worker_id: str,
        lease_ttl_s: float = 30.0,
    ) -> RunRecord | None:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await self._reclaim_expired_in_tx(conn)

                # Lock agent_threads FIRST (matching create_run / request_cancel lock order)
                # to eliminate AB-BA deadlocks, and skip threads with active leases OR parked
                # `waiting_for_subtasks` parent runs.
                t_cur = await conn.execute(
                    """
                    SELECT t.thread_id
                    FROM agent_threads t
                    WHERE EXISTS (
                        SELECT 1 FROM agent_runs r
                        WHERE r.thread_id = t.thread_id
                          AND r.status = 'pending'
                          AND r.available_at <= NOW()
                    )
                    AND NOT EXISTS (
                        SELECT 1 FROM agent_thread_leases l
                        WHERE l.thread_id = t.thread_id
                          AND l.expires_at > NOW()
                    )
                    AND NOT EXISTS (
                        SELECT 1 FROM agent_runs w
                        WHERE w.thread_id = t.thread_id
                          AND w.status = 'waiting_for_subtasks'
                    )
                    ORDER BY (
                        SELECT MIN(r2.available_at)
                        FROM agent_runs r2
                        WHERE r2.thread_id = t.thread_id
                          AND r2.status = 'pending'
                          AND r2.available_at <= NOW()
                    ) ASC
                    FOR UPDATE OF t SKIP LOCKED
                    LIMIT 1
                    """
                )
                t_row = await t_cur.fetchone()
                if t_row is None:
                    return None
                thread_id = str(t_row["thread_id"])

                cur = await conn.execute(
                    """
                    SELECT r.run_id
                    FROM agent_runs r
                    WHERE r.thread_id = %s
                      AND r.status = 'pending'
                      AND r.available_at <= NOW()
                    ORDER BY r.available_at ASC, r.created_at ASC
                    FOR UPDATE OF r SKIP LOCKED
                    LIMIT 1
                    """,
                    (thread_id,),
                )
                candidate = await cur.fetchone()
                if candidate is None:
                    return None
                run_id = str(candidate["run_id"])

                # Nested savepoint guarantees fencing token increment is rolled back cleanly
                # if the lease INSERT ever loses a race.
                try:
                    async with conn.transaction():
                        tok_cur = await conn.execute(
                            """
                            UPDATE agent_threads
                            SET last_fencing_token = last_fencing_token + 1,
                                status = 'busy',
                                updated_at = NOW()
                            WHERE thread_id = %s
                            RETURNING last_fencing_token
                            """,
                            (thread_id,),
                        )
                        tok_row = await tok_cur.fetchone()
                        if tok_row is None:
                            raise _LeaseRaceRollback()
                        fencing_token = int(tok_row["last_fencing_token"])
                        ttl_secs = float(max(1.0, lease_ttl_s))

                        lease_cur = await conn.execute(
                            """
                            INSERT INTO agent_thread_leases (
                                thread_id, run_id, worker_id, fencing_token, acquired_at, expires_at
                            )
                            VALUES (%s, %s, %s, %s, NOW(), NOW() + make_interval(secs => %s))
                            ON CONFLICT (thread_id) DO NOTHING
                            RETURNING thread_id
                            """,
                            (thread_id, run_id, worker_id, fencing_token, ttl_secs),
                        )
                        if await lease_cur.fetchone() is None:
                            raise _LeaseRaceRollback()

                        upd_cur = await conn.execute(
                            """
                            UPDATE agent_runs
                            SET status = 'running',
                                worker_id = %s,
                                lease_owner = %s,
                                fencing_token = %s,
                                lease_expires_at = NOW() + make_interval(secs => %s),
                                attempt = attempt + 1,
                                started_at = NOW(),
                                updated_at = NOW()
                            WHERE run_id = %s AND status = 'pending'
                            RETURNING *
                            """,
                            (worker_id, worker_id, fencing_token, ttl_secs, run_id),
                        )
                        claimed = await upd_cur.fetchone()
                        if claimed is None:
                            raise _LeaseRaceRollback()
                        return _row_to_run(claimed)
                except _LeaseRaceRollback:
                    return None

    async def renew_lease(
        self,
        *,
        run_id: str,
        thread_id: str,
        worker_id: str,
        fencing_token: int,
        lease_ttl_s: float = 30.0,
    ) -> bool:
        ttl_secs = float(max(1.0, lease_ttl_s))
        async with self._pool.connection() as conn:
            async with conn.transaction():
                l_cur = await conn.execute(
                    """
                    UPDATE agent_thread_leases
                    SET expires_at = NOW() + make_interval(secs => %s)
                    WHERE thread_id = %s
                      AND run_id = %s
                      AND worker_id = %s
                      AND fencing_token = %s
                      AND expires_at > NOW()
                    RETURNING thread_id
                    """,
                    (ttl_secs, thread_id, run_id, worker_id, fencing_token),
                )
                if await l_cur.fetchone() is None:
                    return False

                r_cur = await conn.execute(
                    """
                    UPDATE agent_runs
                    SET lease_expires_at = NOW() + make_interval(secs => %s), updated_at = NOW()
                    WHERE run_id = %s
                      AND status = 'running'
                      AND worker_id = %s
                      AND fencing_token = %s
                    RETURNING run_id
                    """,
                    (ttl_secs, run_id, worker_id, fencing_token),
                )
                return await r_cur.fetchone() is not None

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
        async with self._pool.connection() as conn:
            async with conn.transaction():
                # Strictly validate lease ownership via `(worker_id, fencing_token)` before committing
                l_cur = await conn.execute(
                    """
                    DELETE FROM agent_thread_leases
                    WHERE thread_id = %s
                      AND run_id = %s
                      AND worker_id = %s
                      AND fencing_token = %s
                    RETURNING thread_id
                    """,
                    (thread_id, run_id, worker_id, fencing_token),
                )
                if await l_cur.fetchone() is None:
                    raise LeaseLostError(
                        f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                        f"lost lease ownership for run {run_id!r} on thread {thread_id!r}."
                    )

                r_cur = await conn.execute(
                    """
                    UPDATE agent_runs
                    SET status = %s,
                        result = %s,
                        interrupts = %s,
                        error = %s,
                        completed_at = NOW(),
                        lease_expires_at = NULL,
                        updated_at = NOW()
                    WHERE run_id = %s
                      AND status = 'running'
                      AND worker_id = %s
                      AND fencing_token = %s
                    RETURNING *
                    """,
                    (
                        status,
                        _to_jsonb(result),
                        _to_jsonb(interrupts),
                        error,
                        run_id,
                        worker_id,
                        fencing_token,
                    ),
                )
                row = await r_cur.fetchone()
                if row is None:
                    raise LeaseLostError(
                        f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                        f"could not finalize run {run_id!r}."
                    )

                new_t_status: ThreadStatus = (
                    "interrupted"
                    if status == "interrupted"
                    else ("error" if status in ("error", "timeout") else "idle")
                )
                await conn.execute(
                    """
                    UPDATE agent_threads
                    SET status = %s, updated_at = NOW()
                    WHERE thread_id = %s AND last_fencing_token = %s
                    """,
                    (new_t_status, thread_id, fencing_token),
                )
                return _row_to_run(row)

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
        delay_secs = float(max(0.0, delay_s))
        async with self._pool.connection() as conn:
            async with conn.transaction():
                l_cur = await conn.execute(
                    """
                    DELETE FROM agent_thread_leases
                    WHERE thread_id = %s
                      AND run_id = %s
                      AND worker_id = %s
                      AND fencing_token = %s
                    RETURNING thread_id
                    """,
                    (thread_id, run_id, worker_id, fencing_token),
                )
                if await l_cur.fetchone() is None:
                    raise LeaseLostError(
                        f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                        f"lost lease while retrying run {run_id!r}."
                    )
                r_cur = await conn.execute(
                    """
                    UPDATE agent_runs
                    SET status = 'pending',
                        error = %s,
                        worker_id = NULL,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        available_at = NOW() + make_interval(secs => %s),
                        updated_at = NOW()
                    WHERE run_id = %s
                      AND status = 'running'
                      AND worker_id = %s
                      AND fencing_token = %s
                    RETURNING *
                    """,
                    (error, delay_secs, run_id, worker_id, fencing_token),
                )
                row = await r_cur.fetchone()
                if row is None:
                    raise LeaseLostError(
                        f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                        f"could not retry run {run_id!r}."
                    )
                await conn.execute(
                    """
                    UPDATE agent_threads
                    SET status = 'idle', updated_at = NOW()
                    WHERE thread_id = %s AND status = 'busy' AND last_fencing_token = %s
                    """,
                    (thread_id, fencing_token),
                )
                return _row_to_run(row)

    async def park_run_for_subtasks(
        self,
        *,
        run_id: str,
        thread_id: str,
        worker_id: str,
        fencing_token: int,
    ) -> RunRecord:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                l_cur = await conn.execute(
                    """
                    DELETE FROM agent_thread_leases
                    WHERE thread_id = %s
                      AND run_id = %s
                      AND worker_id = %s
                      AND fencing_token = %s
                    RETURNING thread_id
                    """,
                    (thread_id, run_id, worker_id, fencing_token),
                )
                if await l_cur.fetchone() is None:
                    raise LeaseLostError(
                        f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                        f"lost lease while parking run {run_id!r} for subtasks."
                    )

                r_cur = await conn.execute(
                    """
                    UPDATE agent_runs
                    SET status = 'waiting_for_subtasks',
                        worker_id = NULL,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        updated_at = NOW()
                    WHERE run_id = %s
                      AND status = 'running'
                      AND worker_id = %s
                      AND fencing_token = %s
                    RETURNING *
                    """,
                    (run_id, worker_id, fencing_token),
                )
                row = await r_cur.fetchone()
                if row is None:
                    raise LeaseLostError(
                        f"Stale worker {worker_id!r} (fencing_token={fencing_token}) "
                        f"could not park run {run_id!r}."
                    )

                await conn.execute(
                    """
                    UPDATE agent_threads
                    SET status = 'waiting', updated_at = NOW()
                    WHERE thread_id = %s AND last_fencing_token = %s
                    """,
                    (thread_id, fencing_token),
                )
                return _row_to_run(row)

    async def requeue_waiting_parent(
        self,
        *,
        run_id: str,
        command: dict[str, Any],
    ) -> RunRecord | None:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                lock_cur = await conn.execute(
                    "SELECT status FROM agent_runs WHERE run_id = %s FOR UPDATE",
                    (run_id,),
                )
                locked = await lock_cur.fetchone()
                if locked is None or locked["status"] != "waiting_for_subtasks":
                    return None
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
                    (_to_jsonb(command), run_id),
                )
                row = await upd.fetchone()
                return _row_to_run(row) if row is not None else None

    async def release_lease(
        self,
        *,
        thread_id: str,
        run_id: str,
        worker_id: str,
        fencing_token: int,
        requeue_if_running: bool = False,
    ) -> bool:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                l_cur = await conn.execute(
                    """
                    DELETE FROM agent_thread_leases
                    WHERE thread_id = %s
                      AND run_id = %s
                      AND worker_id = %s
                      AND fencing_token = %s
                    RETURNING thread_id
                    """,
                    (thread_id, run_id, worker_id, fencing_token),
                )
                if await l_cur.fetchone() is None:
                    return False

                if requeue_if_running:
                    await conn.execute(
                        """
                        UPDATE agent_runs
                        SET status = 'pending',
                            worker_id = NULL,
                            lease_owner = NULL,
                            lease_expires_at = NULL,
                            updated_at = NOW()
                        WHERE run_id = %s
                          AND status = 'running'
                          AND worker_id = %s
                          AND fencing_token = %s
                        """,
                        (run_id, worker_id, fencing_token),
                    )
                await conn.execute(
                    """
                    UPDATE agent_threads
                    SET status = 'idle', updated_at = NOW()
                    WHERE thread_id = %s AND status = 'busy' AND last_fencing_token = %s
                    """,
                    (thread_id, fencing_token),
                )
                return True

    async def request_cancel(
        self,
        *,
        run_id: str,
        thread_id: str | None = None,
    ) -> tuple[RunRecord, bool]:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await self._reclaim_expired_in_tx(conn)
                if thread_id is not None:
                    await conn.execute(
                        "SELECT thread_id FROM agent_threads WHERE thread_id = %s FOR UPDATE",
                        (thread_id,),
                    )
                    cur = await conn.execute(
                        "SELECT * FROM agent_runs WHERE run_id = %s AND thread_id = %s FOR UPDATE",
                        (run_id, thread_id),
                    )
                else:
                    t_lookup = await conn.execute(
                        "SELECT thread_id FROM agent_runs WHERE run_id = %s",
                        (run_id,),
                    )
                    t_row = await t_lookup.fetchone()
                    if t_row is None:
                        raise KeyError(f"Unknown run {run_id!r}.")
                    await conn.execute(
                        "SELECT thread_id FROM agent_threads WHERE thread_id = %s FOR UPDATE",
                        (t_row["thread_id"],),
                    )
                    cur = await conn.execute(
                        "SELECT * FROM agent_runs WHERE run_id = %s FOR UPDATE",
                        (run_id,),
                    )
                row = await cur.fetchone()
                if row is None:
                    raise KeyError(f"Unknown run {run_id!r}.")
                if row["status"] in TERMINAL_RUN_STATUSES:
                    return _row_to_run(row), False
                if row["status"] in ("pending", "waiting_for_subtasks"):
                    err_msg = (
                        "Cancelled while waiting for subtasks."
                        if row["status"] == "waiting_for_subtasks"
                        else "Cancelled before execution started."
                    )
                    upd = await conn.execute(
                        """
                        UPDATE agent_runs
                        SET status = 'cancelled',
                            cancel_requested = TRUE,
                            error = %s,
                            completed_at = NOW(),
                            updated_at = NOW()
                        WHERE run_id = %s AND status IN ('pending', 'waiting_for_subtasks')
                        RETURNING *
                        """,
                        (err_msg, run_id),
                    )
                    cancelled = await upd.fetchone()
                    assert cancelled is not None
                    await conn.execute(
                        """
                        UPDATE agent_threads
                        SET status = 'idle', updated_at = NOW()
                        WHERE thread_id = %s
                          AND status IN ('busy', 'waiting')
                          AND NOT EXISTS (
                              SELECT 1 FROM agent_thread_leases l
                              WHERE l.thread_id = %s AND l.expires_at > NOW()
                          )
                          AND NOT EXISTS (
                              SELECT 1 FROM agent_runs r2
                              WHERE r2.thread_id = %s
                                AND r2.run_id <> %s
                                AND r2.status IN ('running', 'waiting_for_subtasks')
                          )
                        """,
                        (row["thread_id"], row["thread_id"], row["thread_id"], run_id),
                    )
                    return _row_to_run(cancelled), False
                upd_running = await conn.execute(
                    """
                    UPDATE agent_runs
                    SET cancel_requested = TRUE, updated_at = NOW()
                    WHERE run_id = %s AND status = 'running'
                    RETURNING *
                    """,
                    (run_id,),
                )
                running_row = await upd_running.fetchone()
                return _row_to_run(running_row or row), True

    async def heartbeat_worker(
        self,
        *,
        worker_id: str,
        hostname: str,
        max_jobs: int,
        active_jobs: int,
    ) -> WorkerHeartbeat:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                INSERT INTO agent_workers (worker_id, hostname, max_jobs, active_jobs, started_at, last_heartbeat_at)
                VALUES (%s, %s, %s, %s, NOW(), NOW())
                ON CONFLICT (worker_id) DO UPDATE
                SET hostname = EXCLUDED.hostname,
                    max_jobs = EXCLUDED.max_jobs,
                    active_jobs = EXCLUDED.active_jobs,
                    last_heartbeat_at = NOW()
                RETURNING *
                """,
                (worker_id, hostname, max_jobs, active_jobs),
            )
            row = await cur.fetchone()
            assert row is not None
            return _row_to_worker(row)

    async def remove_worker(self, worker_id: str) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "DELETE FROM agent_workers WHERE worker_id = %s",
                (worker_id,),
            )

    async def list_active_workers(self, *, stale_after_s: float = 45.0) -> list[WorkerHeartbeat]:
        stale_secs = float(max(1.0, stale_after_s))
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT * FROM agent_workers
                WHERE last_heartbeat_at >= NOW() - make_interval(secs => %s)
                ORDER BY started_at ASC
                """,
                (stale_secs,),
            )
            rows = await cur.fetchall()
            return [_row_to_worker(r) for r in rows]

    async def list_waiting_parent_run_ids(self, *, limit: int = 200) -> list[str]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT run_id FROM agent_runs
                WHERE status = 'waiting_for_subtasks'
                ORDER BY updated_at ASC
                LIMIT %s
                """,
                (limit,),
            )
            return [str(r["run_id"]) for r in await cur.fetchall()]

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
        cid = f"cron_{uuid.uuid4().hex[:16]}"
        async with self._pool.connection() as conn:
            if next_run_at is not None:
                cur = await conn.execute(
                    """
                    INSERT INTO agent_crons (
                        cron_id, thread_id, user_id, graph_id, schedule,
                        input, config, webhook_url, enabled, next_run_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, TRUE, %s)
                    RETURNING *
                    """,
                    (
                        cid,
                        tid,
                        uid,
                        graph_id,
                        schedule,
                        _to_jsonb(input_data or {}),
                        _to_jsonb(config or {}),
                        webhook_url,
                        next_run_at,
                    ),
                )
            else:
                cur = await conn.execute(
                    """
                    INSERT INTO agent_crons (
                        cron_id, thread_id, user_id, graph_id, schedule,
                        input, config, webhook_url, enabled, next_run_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, TRUE, NOW())
                    RETURNING *
                    """,
                    (
                        cid,
                        tid,
                        uid,
                        graph_id,
                        schedule,
                        _to_jsonb(input_data or {}),
                        _to_jsonb(config or {}),
                        webhook_url,
                    ),
                )
            row = await cur.fetchone()
            assert row is not None
            return _row_to_cron(row)

    async def get_cron(self, cron_id: str) -> CronRecord | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM agent_crons WHERE cron_id = %s",
                (cron_id,),
            )
            row = await cur.fetchone()
            return _row_to_cron(row) if row is not None else None

    async def list_crons(
        self,
        *,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[CronRecord]:
        async with self._pool.connection() as conn:
            if user_id is not None:
                cur = await conn.execute(
                    "SELECT * FROM agent_crons WHERE user_id = %s ORDER BY created_at DESC LIMIT %s",
                    (user_id, limit),
                )
            else:
                cur = await conn.execute(
                    "SELECT * FROM agent_crons ORDER BY created_at DESC LIMIT %s",
                    (limit,),
                )
            return [_row_to_cron(r) for r in await cur.fetchall()]

    async def delete_cron(self, cron_id: str) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM agent_crons WHERE cron_id = %s RETURNING cron_id",
                (cron_id,),
            )
            return await cur.fetchone() is not None

    async def claim_due_crons(
        self,
        *,
        next_run_fn: Any,
        limit: int = 20,
    ) -> list[CronRecord]:
        claimed: list[CronRecord] = []
        async with self._pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    """
                    SELECT *, NOW() AS server_now
                    FROM agent_crons
                    WHERE enabled = TRUE AND next_run_at <= NOW()
                    ORDER BY next_run_at ASC
                    FOR UPDATE SKIP LOCKED
                    LIMIT %s
                    """,
                    (limit,),
                )
                rows = await cur.fetchall()
                for row in rows:
                    srv_now = row["server_now"]
                    nxt = next_run_fn(str(row["schedule"]), srv_now)
                    upd = await conn.execute(
                        """
                        UPDATE agent_crons
                        SET last_run_at = NOW(), next_run_at = %s, updated_at = NOW()
                        WHERE cron_id = %s
                        RETURNING *
                        """,
                        (nxt, row["cron_id"]),
                    )
                    u_row = await upd.fetchone()
                    if u_row is not None:
                        claimed.append(_row_to_cron(u_row))
        return claimed
