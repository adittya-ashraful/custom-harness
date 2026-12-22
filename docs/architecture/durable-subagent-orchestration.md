# Durable Async Sub-Agent Orchestration

Architecture reference for distributed, crash-recoverable, multi-worker sub-agent orchestration in the **Custom AI Harness** (`src/harness/agent_server/`).

---

## 1. Overview & Architectural Invariants

The Distributed Agent Server upgrades both blocking `task` fan-out and background `start_async_task` sub-agents to **Durable Async Sub-Agent Orchestration** backed by PostgreSQL (`agent_subtasks` + `agent_runs`) and Redis Pub/Sub.

Five non-negotiable invariants are enforced across all components:

1. **No Worker Pool Deadlock:** When a parent orchestrator dispatches blocking `task` calls inside a `QueueWorker`, it checkpoints state via LangGraph `interrupt({"type": "waiting_for_subtasks", ...})`, transitions `agent_runs.status` to `waiting_for_subtasks`, and immediately releases both its `agent_thread_leases` row and its worker slot. Even with `N_JOBS_PER_WORKER=1`, the same worker executes all child subtasks and then resumes the parent without deadlocking.
2. **Isolated Sub-Agent Threads:** Every subtask executes on its own unique `subtask_thread_id` (`sub_<uuid_hex>`) with its own LangGraph checkpoints, never on `parent_thread_id`. Siblings run in true parallel unobstructed by the parent's per-thread lease while retaining `parent_run_id` and `parent_thread_id` linkage.
3. **Idempotent Spawning, Wave Isolation, Fencing & Safe Retries:**
   - `UNIQUE (parent_run_id, idempotency_key)` ensures parent crash-replays reuse existing subtask rows instead of spawning duplicates.
   - Wave-scoped `batch_id` ensures multi-wave runs aggregate only the current wave's subtasks and merge deltas authoritatively against live parent `base_files` upon resume (preventing false conflicts on pre-existing files).
   - Monotonic `fencing_token` + `worker_id` validation on `heartbeat_subtask`, `ack_subtask`, `nack_subtask`, `mark_subtask_waiting`, `mark_cancelled_by_worker`, and `release_subtask_for_shutdown` prevents stale workers from corrupting state (`SubtaskLeaseLostError`).
   - `SubtaskRetryPolicy` applies jittered exponential backoff up to `max_attempts` for transient errors and fails fast on deterministic non-retryable exceptions (`PermissionError`, `ValueError`, `KeyError`, `TypeError`).
4. **Atomic Single-Resume Guarantee (Priority & Attempt Safe):** PostgreSQL `SELECT ... FOR UPDATE` on `agent_runs` + `WHERE status = 'waiting_for_subtasks'` transitions the parent `waiting_for_subtasks -> pending` **exactly once** when all non-detached subtasks reach terminal states, preserving original queue priority (`LEAST(available_at, created_at)`) and preventing retry `attempt` inflation (`GREATEST(0, attempt - 1)`).
5. **Accurate Dual-Level Concurrency:** `DualConcurrencyScheduler` accounts for parent runs and child subtasks (both blocking and detached) in one unified slot pool (`active_runs + active_subtasks <= N_JOBS_PER_WORKER`, default `10`) with zero double-counting, while `SubtaskStore.claim_next_subtask()` enforces `MAX_SUBAGENTS_PER_RUN` (default `5`) atomically per `parent_run_id`.

---

## 2. Lifecycle Flow

```mermaid
sequenceDiagram
    participant API as FastAPI API Server
    participant PG as PostgreSQL (agent_runs + agent_subtasks)
    participant RD as Redis Pub/Sub
    participant W1 as QueueWorker A
    participant W2 as QueueWorker B

    API->>PG: POST /runs (status=pending)
    API->>RD: publish_wake(run_id)
    W1->>PG: claim_next_run (fencing_token=1)
    W1->>PG: SubtaskDispatcher.dispatch_and_park (DAG validate + wave batch_id + enqueue)
    W1->>RD: publish_wake(subtask_ids)
    W1->>PG: park_run_for_subtasks (status=waiting_for_subtasks, release lease + slot)
    W1->>RD: publish_event(run_id, "waiting_for_subtasks")

    par Isolated Sub-Agent Threads
        W1->>PG: claim_next_subtask (subtask_thread_id=sub_1, MAX_SUBAGENTS_PER_RUN)
        W2->>PG: claim_next_subtask (subtask_thread_id=sub_2, MAX_SUBAGENTS_PER_RUN)
        W1->>RD: publish parent SSE "subtask_progress" (live astream custom events)
        W1->>PG: ack_subtask(fencing_token=1) + unlock_dependents
        W1->>RD: publish harness:subtask:completed + parent SSE "subtask"
        W2->>PG: ack_subtask(fencing_token=1) + unlock_dependents
        W2->>RD: publish harness:subtask:completed + parent SSE "subtask"
    end

    W2->>PG: SELECT ... FOR UPDATE (all non-detached terminal -> pending ONCE)
    W2->>RD: publish_wake(parent_run_id)
    W1->>PG: claim_next_run (Command(resume=aggregated_results))
    W1->>PG: finish_run (status=success)
    W1->>RD: publish_event(run_id, "end")
```

### Detached Background Sub-Agents & Sub-Agent HITL
- **Detached Mode (`start_async_task`):** Enqueues durable `agent_subtasks` with `input["detached"]=True`. Detached subtasks are excluded from `try_resume_parent_if_all_terminal()` so they never stall blocking sync waves, and are automatically delivered into parent state during `init_and_ingest` via `ingest_durable_detached_subtasks()`.
- **Sub-Agent `GraphInterrupt` (`status="waiting"`):** If a worker hits an internal LangGraph `interrupt()`, `QueueWorker._execute_subtask()` marks the subtask `status="waiting"` via `mark_subtask_waiting()` and emits `"subtask_interrupted"` onto the parent SSE stream rather than reporting silent `"success"`.

---

## 3. Database Schema (`migrations/002_agent_subtasks.sql` & `003_mcp_and_server_upgrades.sql`)

- **`agent_runs` updates:** Adds `parent_run_id`, `cancel_requested`, `webhook_url`, and `idempotency_key`, supporting `waiting_for_subtasks` (paired with `agent_threads.status = 'waiting'`).
- **`agent_subtasks` table:**
  - Identity & linkage: `task_id` (`UUID PK`), `parent_run_id`, `parent_thread_id`, `subtask_thread_id` (`UNIQUE`), wave-scoped `batch_id`, and `idempotency_key` (`UNIQUE (parent_run_id, idempotency_key)`).
  - DAG & payloads: `agent_type`, `status` (`blocked | pending | running | waiting | success | error | cancelled`), `depends_on` (`JSONB` array of `task_id` UUIDs), `input` (`JSONB`, including `detached`, `followup_messages`, `base_versions`, `delivered`), `result` (`JSONB`), `error` (`TEXT`).
  - Scheduling, retries & fencing: `attempt`, `max_attempts`, `available_at`, `worker_id`, `fencing_token`, `heartbeat_at`, `lease_expires_at`, `acked_at`, `created_at`, `updated_at` — computed with server-side Postgres `NOW() + make_interval(...)` timestamps.
  - Partial indexes on `(status, available_at, created_at) WHERE status = 'pending'`, `(lease_expires_at) WHERE status = 'running'`, and `(parent_run_id, batch_id) WHERE batch_id IS NOT NULL`.

---

## 4. Module Structure

| Module | Responsibility |
| :--- | :--- |
| [`subtasks/models.py`](../../src/harness/agent_server/subtasks/models.py) | `SubtaskStatus`, `SubtaskSpecInput`, `SubtaskRecord`, `SubtaskResponse`, `SubtaskRetryPolicy`, `DAGCycleError`, `SubtaskLeaseLostError`, `compute_subtask_idempotency_key`, `make_subtask_thread_id` |
| [`subtasks/store.py`](../../src/harness/agent_server/subtasks/store.py) | `SubtaskStore` protocol, `InMemorySubtaskStore`, and `PostgresSubtaskStore` (idempotent `ON CONFLICT` batch enqueue, `FOR UPDATE OF s SKIP LOCKED` + `pg_advisory_xact_lock`, fencing-checked `heartbeat`/`ack`/`nack`/`mark_subtask_waiting`, single-subtask `cancel`/`retry`/`requeue_with_followup`, `unlock_dependents`, `reclaim_stale_subtasks`, `cancel_subtasks_for_parent`, atomic `try_resume_parent_if_all_terminal`) |
| [`subtasks/dispatcher.py`](../../src/harness/agent_server/subtasks/dispatcher.py) | `SubtaskDispatcher` — DAG validation, wave-scoped `batch_id` fan-out, and `dispatch_and_park()` via LangGraph `interrupt({"type": "waiting_for_subtasks", ...})` |
| [`subtasks/recovery.py`](../../src/harness/agent_server/subtasks/recovery.py) | `SubtaskRecoverySweeper` — periodic sweeper reclaiming expired leases/stale heartbeats, reconciling stranded `waiting_for_subtasks` parents, and cancelling orphaned active subtasks of terminal parents |
| [`orchestration/dependency.py`](../../src/harness/agent_server/orchestration/dependency.py) | Kahn's algorithm cycle detection (`validate_subtask_dag`) and blocked-subtask promotion / upstream failure cascading (`evaluate_blocked_subtasks`) |
| [`orchestration/scheduler.py`](../../src/harness/agent_server/orchestration/scheduler.py) | `DualConcurrencyScheduler` — unified single slot pool enforcing `N_JOBS_PER_WORKER` and `MAX_SUBAGENTS_PER_RUN` without double-counting |
| [`orchestration/aggregator.py`](../../src/harness/agent_server/orchestration/aggregator.py) | `SubtaskAggregator` — builds deterministic wave-scoped resume payloads and merges worker VFS deltas safely via `merge_worker_deltas()` |
| [`orchestration/manager.py`](../../src/harness/agent_server/orchestration/manager.py) | `SubtaskOrchestrationManager` — coordinates terminal handling, DAG unlocking, `harness:subtask:completed` broadcasts, atomic parent resume, and cascading cancellation |
| [`pubsub/`](../../src/harness/agent_server/pubsub/) | `SUBTASK_COMPLETED_CHANNEL` (`harness:subtask:completed`) and per-subtask control channels (`subtask_control_channel(task_id)`) |
| [`worker.py`](../../src/harness/agent_server/worker.py) | `QueueWorker` — claims runs and subtasks, parks/resumes waiting parents, streams live `subtask_progress`, handles crash-idempotent `subtask_thread_id` checkpoints, and runs `SubtaskRecoverySweeper` |
| [`routers/runs.py`](../../src/harness/agent_server/routers/runs.py) | Subtask REST endpoints (`GET .../subtasks`, `GET .../subtasks/{task_id}`, `POST .../subtasks/{task_id}/cancel`, `POST .../subtasks/{task_id}/retry`) and cascading parent-to-child cancellation |
| [`core/spawner.py`](../../src/harness/core/spawner.py) & [`graph.py`](../../src/harness/graph.py) | Routes `task` and `*_async_task` calls through `SubtaskDispatcher` / `SubtaskStore` inside `QueueWorker`, with in-process DAG + `AsyncTaskManager` fallback for standalone `OrchestratorAgent` |

---

## 5. Configuration Reference (`.env`)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `N_JOBS_PER_WORKER` | `10` | Unified concurrency cap per worker container (`active_runs + active_subtasks`) |
| `MAX_SUBAGENTS_PER_RUN` | `5` | Maximum concurrently running subtasks per `parent_run_id` across the cluster |
| `SUBTASK_LEASE_TTL_S` | `30.0` | Lease TTL in seconds for a claimed subtask |
| `SUBTASK_HEARTBEAT_INTERVAL_S` | `10.0` | Heartbeat renewal interval for running subtasks |
| `SUBTASK_RECOVERY_INTERVAL_S` | `5.0` | Sweep interval in seconds for `SubtaskRecoverySweeper` |
| `SUBTASK_MAX_ATTEMPTS` | `3` | Default maximum retry attempts for transient subtask failures / worker crashes |
| `SUBTASK_RETRY_BASE_DELAY_S` | `2.0` | Base delay in seconds for jittered exponential retry backoff |
| `SUBTASK_RETRY_MAX_DELAY_S` | `60.0` | Maximum retry backoff cap in seconds |

---

## 6. Verification

Verified by unit tests (`tests/unit/test_durable_subagent_orchestration.py`, `test_phase_a_p0_fixes.py`, `test_phase_c_durable_async_and_sql.py`, `test_phase_e_server_features_and_ops.py`) and optional live integration tests (`tests/integration/test_agent_server_postgres_redis.py`):
- Zero worker-pool deadlock with `N_JOBS_PER_WORKER=1` and isolated `subtask_thread_id` checkpoints.
- True parallel sibling execution unobstructed by parent per-thread lease + authoritative wave-scoped VFS delta merging.
- DAG diamond execution ordering, cycle/missing-dep rejection (`DAGCycleError`), and upstream permanent failure cascading.
- Dual-level concurrency enforcement (`MAX_SUBAGENTS_PER_RUN` + unified `N_JOBS_PER_WORKER`).
- Mid-execution worker crash recovery, stranded-parent reconciliation, orphan subtask cleanup, stale fencing-token rejection (`SubtaskLeaseLostError`), and idempotent replay.
- Simultaneous multi-sibling completion race resuming parent **exactly once**, multi-wave fan-out, detached durable async sub-agents, sub-agent `GraphInterrupt -> waiting`, and single-subtask cancel/retry endpoints.
