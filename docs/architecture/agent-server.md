# Distributed Agent Server (API Server + Queue Worker)

The **Custom AI Harness** Agent Server strictly separates the **Stateless HTTP/SSE API Plane** from the **Agent Execution Plane**, running both roles from a single shared Docker image so API servers and workers scale independently.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    CLIENT["Clients (HTTP / SSE / Webhooks)"] -->|"Bearer Auth + Rate Limit + traceparent"| API["Stateless API Server(s) (app.py + runtime.py)"]
    API -->|"CRUD, enqueue runs, read checkpoints"| PG["PostgreSQL + pgvector (migrations 001-003)"]
    API <-->|"wake, SSE replay/events, cancel, mcp:sync"| REDIS["Redis Pub/Sub"]
    PG <-->|"SKIP LOCKED + fencing leases + subtasks + crons"| WORKER["QueueWorker Fleet (worker.py, N_JOBS_PER_WORKER=10)"]
    REDIS <-->|"stream events, wake, cancel, mcp:sync"| WORKER
    WORKER -->|"execute LangGraph + sub-agents + MCP"| GRAPH["Orchestrator & WorkerGraph"]
    WORKER -->|"POST terminal callback"| HOOK["Webhook Endpoints (SSRF-guarded)"]
```

### Core Architectural Guarantees
- **Single Docker Image, Separate Roles:** [`docker/Dockerfile`](../../docker/Dockerfile) builds one image (`harness-agent-server:latest`) powering both `api` containers (`uvicorn harness.agent_server.app:create_app --factory`) and `worker` containers (`python -m harness.agent_server.worker`).
- **API Server Never Executes Agents:** [`app.py`](../../src/harness/agent_server/app.py) and [`runtime.py`](../../src/harness/agent_server/runtime.py) only enqueue runs in PostgreSQL, read checkpoints directly (`aget_tuple`/`alist`), broadcast wake/cancel/MCP-sync signals on Redis, and forward SSE streams.
- **Durable Postgres Task Queue & Fencing Leases:** [`queue/postgres.py`](../../src/harness/agent_server/queue/postgres.py) and migrations [`001`](../../migrations/001_agent_server_queue.sql)–[`003`](../../migrations/003_mcp_and_server_upgrades.sql) (applied via [`migrate.py`](../../src/harness/agent_server/migrate.py) / `harness migrate`) enforce:
  - Lock-free claiming (`FOR UPDATE SKIP LOCKED`) with uniform `agent_threads -> agent_runs` lock ordering, savepoint rollback on lease races, and server-side Postgres `NOW() + make_interval(...)` timestamps.
  - Per-thread mutual exclusion via `agent_thread_leases (thread_id PRIMARY KEY)` — at most 1 run runs per thread at a time, and threads with a parked `waiting_for_subtasks` run cannot claim a second run.
  - Monotonic `fencing_token` per thread (`agent_threads.last_fencing_token`) validated on `renew_lease`, `finish_run`, `retry_run`, `park_run_for_subtasks`, and `release_lease` (`LeaseLostError`).
  - Durable `cancel_requested`, `Idempotency-Key` deduplication, `multitask_strategy` (`enqueue` | `reject` | `interrupt` | `rollback`), run-level timeouts (`status="timeout"`), transient parent-run exponential-backoff retries (`retry_run`), SSRF-guarded completion webhooks, and durable recurring `agent_crons`.
- **Redis Pub/Sub + Non-Cancelling Resumable SSE:** [`pubsub/redis.py`](../../src/harness/agent_server/pubsub/redis.py) coordinates `harness:queue:wake`, `harness:run:{run_id}:events`, `harness:run:{run_id}:control`, `harness:subtask:*`, and `harness:mcp:sync`, with bounded event replay lists (`LTRIM`), active `seq_key` TTL extension, reconnect preserving `last_sent_seq`, and non-cancelling `asyncio.wait` SSE keepalives.
- **Auth, RBAC, Rate Limiting & Observability:** [`auth.py`](../../src/harness/agent_server/auth.py) and [`metrics.py`](../../src/harness/agent_server/metrics.py) provide optional Bearer / `X-API-Key` auth (`HARNESS_AUTH_MODE`, `HARNESS_API_KEYS`, `HARNESS_ADMIN_API_KEYS`), per-tenant `user_id` isolation, CORS, sliding-window rate limiting, Prometheus `GET /metrics`, W3C `traceparent` forwarding, and opt-in structured JSON logging (`HARNESS_LOG_JSON=true`).
- **Bounded Worker Concurrency:** [`worker.py`](../../src/harness/agent_server/worker.py) executes up to `N_JOBS_PER_WORKER` (default `10`) combined parent runs + durable subtasks per worker container with configurable `durability` (`async` | `sync` | `exit`).

---

## 2. Package Structure (`src/harness/agent_server/`)

| Module | Responsibility |
| :--- | :--- |
| [`app.py`](../../src/harness/agent_server/app.py) | FastAPI factory (`create_app`), lifespan (`startup` before lazy `mcp_manager`), CORS, rate-limiting & observability middleware, `/health`, `/ready` (`503` on DB/Redis outage), `/metrics` |
| [`runtime.py`](../../src/harness/agent_server/runtime.py) | Stateless API-plane container (`QueueStore`, `SubtaskStore`, `PubSubBroker`, read-only `checkpointer`, `MemoryManager`, `MCPConfigStore`, `MCPManager`, `AssistantRegistry`) |
| [`auth.py`](../../src/harness/agent_server/auth.py) | `APIKeyAuthenticator`, `AuthPrincipal`, `enforce_tenant_user_id`, `assert_owns_resource`, `SlidingWindowRateLimiter`, `require_auth`, `require_admin` |
| [`metrics.py`](../../src/harness/agent_server/metrics.py) | Zero-dependency Prometheus `0.0.4` `MetricsRegistry`, `StructuredJSONFormatter`, and `run_id`/`thread_id`/`task_id`/`traceparent` contextvars |
| [`migrate.py`](../../src/harness/agent_server/migrate.py) | Advisory-locked `run_migrations()` / `harness-migrate` applying `migrations/001..003` + LangGraph `setup()` |
| [`schemas.py`](../../src/harness/agent_server/schemas.py) | Pydantic v2 request/response schemas for threads, runs, resume, assistants, crons, and MCP |
| [`worker.py`](../../src/harness/agent_server/worker.py) | `QueueWorker` claiming runs & subtasks, lease/heartbeat loops, timeouts, transient retries, webhooks, `tick_crons_once()` cron scheduler, `state_update_only`, MCP sync listener, and `SubtaskRecoverySweeper` |
| [`queue/`](../../src/harness/agent_server/queue/) | `QueueStore` protocol, `RunRecord`/`ThreadRecord`/`CronRecord`, `PostgresQueueStore`, `InMemoryQueueStore` |
| [`pubsub/`](../../src/harness/agent_server/pubsub/) | `PubSubBroker` protocol, `RedisPubSubBroker`, `InMemoryPubSubBroker` |
| [`routers/`](../../src/harness/agent_server/routers/) | Modular FastAPI routers: `threads.py`, `runs.py`, `mcp.py`, `memories.py`, `assistants.py`, `crons.py` |
| [`subtasks/`](../../src/harness/agent_server/subtasks/) & [`orchestration/`](../../src/harness/agent_server/orchestration/) | Durable subtask storage, DAG dependency engine, dual-level scheduler, delta aggregator, orchestration manager, and recovery sweeper |

---

## 3. REST & SSE Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `POST /api/v1/threads`, `GET /api/v1/threads`, `GET /api/v1/threads/{id}`, `DELETE /api/v1/threads/{id}` | Create, list, inspect, and delete threads (cascading active run/subtask cancel) |
| `POST /api/v1/threads/search` | Filter threads by `user_id`, `status`, and JSONB `metadata` |
| `GET /api/v1/threads/{id}/state`, `POST .../state`, `GET .../history` | Read checkpoint state/history or enqueue state edits/branching |
| `POST /api/v1/threads/{id}/runs` | Enqueue `pending` run (`multitask_strategy`, `Idempotency-Key`, `webhook_url`, `timeout_s`) |
| `POST /api/v1/threads/{id}/runs/wait`, `GET .../runs/{run_id}/join` | Enqueue-and-wait or join an existing run until terminal status |
| `POST /api/v1/threads/{id}/runs/stream`, `GET .../runs/{run_id}/stream` | Stream or rejoin SSE (`Last-Event-ID` replay + non-cancelling keepalive) |
| `GET /api/v1/threads/{id}/runs`, `GET .../runs/{run_id}` | List runs or inspect status, `fencing_token`, result, interrupts, or error |
| `POST /api/v1/threads/{id}/runs/{run_id}/resume`, `/resume/stream` | Strictly validate and enqueue a `Command(resume=...)` run |
| `POST /api/v1/threads/{id}/runs/{run_id}/cancel` | Cancel run + cascade cancellation to child subtasks |
| `GET .../runs/{run_id}/subtasks`, `GET / POST cancel / POST retry .../subtasks/{task_id}` | List, inspect, cancel, or retry durable child subtasks |
| `GET/POST/GET {id}/DELETE /api/v1/assistants` | Manage named `graph_id` assistant configurations |
| `GET/POST/GET {id}/DELETE /api/v1/crons`, `POST /api/v1/crons/{id}/trigger` | Schedule recurring background runs (`5-field cron`, `@every`, `@hourly`, `@daily`, `@weekly`) |
| `GET/POST/POST search/PUT {id}/DELETE {id}/DELETE /api/v1/memories` | Persistent memory CRUD, search, and GDPR user erasure |
| `/api/v1/mcp/...` | Admin-protected distributed MCP 2.0 server, resource, health, and policy management |
| `GET /health`, `GET /ready`, `GET /metrics` | Liveness, Postgres+Redis+worker readiness (`503` on outage), and Prometheus `0.0.4` metrics |

---

## 4. Running & Scaling (CLI & Docker Compose)

```bash
# Run migrations, API server, worker, or local chat via CLI
harness migrate
harness api --host 0.0.0.0 --port 8000
harness worker
harness chat --user-id alice

# Or build once and scale API servers and Queue Workers independently with Docker Compose
docker compose -f docker/docker-compose.yml up --build --scale api=2 --scale worker=3
```
