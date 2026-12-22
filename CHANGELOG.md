# Changelog

All notable changes to the **Custom AI Harness** are documented in this file.

## [Unreleased]

### Added
- **CLI** (`src/harness/main.py`): Added full `argparse` CLI supporting `harness api [--host --port --reload]`, `harness worker`, `harness migrate`, and `harness chat [--thread-id --user-id --message --no-mcp]`.
- **Database Migration Runner** (`src/harness/agent_server/migrate.py`, `migrations/003_mcp_and_server_upgrades.sql`, `pyproject.toml`):
  - Added advisory-locked `run_migrations()` / `harness-migrate` script applying `migrations/*.sql` plus LangGraph checkpointer and store `setup()`.
  - Added `mcp_servers`, `mcp_agent_policies`, `mcp_worker_health`, `agent_crons`, `agent_runs.{cancel_requested,webhook_url,idempotency_key}`, and `agent_subtasks.batch_id`.
- **API Authentication, Tenant Isolation & Rate Limiting** (`src/harness/agent_server/auth.py`, `src/harness/agent_server/app.py`, `src/harness/core/settings.py`):
  - Added optional Bearer / `X-API-Key` authentication (`HARNESS_AUTH_MODE`, `HARNESS_API_KEYS`, `HARNESS_ADMIN_API_KEYS`) with constant-time verification, per-tenant `user_id` ownership enforcement across threads/runs/memories, and admin RBAC on `/api/v1/mcp` and assistant writes.
  - Added optional `CORS_ALLOWED_ORIGINS` middleware and sliding-window `RATE_LIMIT_RPM` rate limiter (`429 Too Many Requests` + `Retry-After`).
- **Distributed MCP 2.0 Control Plane & Resources** (`src/harness/mcp/store.py`, `src/harness/agent_server/pubsub/{base,memory,redis}.py`, `src/harness/agent_server/{runtime,worker}.py`, `src/harness/agent_server/routers/mcp.py`, `src/harness/mcp/{connection,manager}.py`):
  - Added `PostgresMCPConfigStore` and `InMemoryMCPConfigStore` with Redis Pub/Sub `harness:mcp:sync` so server and policy mutations auto-sync to all `QueueWorker` containers with live per-worker health reporting.
  - Added `is_connected()` auto-reconnect, zero-downtime `reload_server()`, `notifications/tools/list_changed` refresh handling, and MCP 2.0 Resources (`list_resources`, `read_resource`, plus REST endpoints).
- **Virtual File System Tools** (`src/harness/filesystem/{base,backend}.py`, `src/harness/tools/{fs,registry,__init__}.py`, `src/harness/subagents/{registry,researcher}.py`):
  - Added recursive `glob` (`**`) and `grep` (`content`, `files_with_matches`, `count`, `glob`, `ignore_case`, `literal`) for both orchestrator and workers.
  - Added paginated `read_file(offset, limit, line_numbers)`, `ls(details=True)` metadata inspection, and recursive `delete_file(recursive=True)`.
- **Tavily Web Search Tool** (`src/harness/tools/web_search.py`, `src/harness/subagents/researcher.py`): Added optional Tavily `web_search` tool (enabled automatically when `TAVILY_API_KEY` is configured) to `ToolRegistry` and the `researcher` sub-agent.
- **Dedicated Sub-Agent Prompts** (`src/harness/prompts/subagents/sql_agent.md`, `src/harness/prompts/subagents/general_purpose.md`): Added dedicated Markdown system prompts for `sql_agent` and `general-purpose`.
- **Smart Memory Features & REST API** (`src/harness/memory/manager.py`, `src/harness/agent_server/routers/memories.py`, `src/harness/core/settings.py`):
  - Added vector semantic deduplication in `save()`, minimum recall similarity floor (`MEMORY_MIN_RECALL_SCORE=0.35`), automatic `MEMORY_MAX_ITEMS_PER_SCOPE` pruning on write, optional `AUTO_EXTRACT_MEMORIES` post-turn extraction hook, and `delete_all_for_user()` GDPR erasure.
  - Mounted `/api/v1/memories` endpoints (`GET`, `POST`, `POST /search`, `PUT /{id}`, `DELETE /{id}`, and `DELETE` GDPR wipe).
- **AgentServer Endpoints & Execution Controls** (`src/harness/agent_server/schemas.py`, `src/harness/agent_server/routers/{runs,threads,assistants,crons}.py`, `src/harness/agent_server/queue/{models,base,memory,postgres}.py`, `src/harness/agent_server/subtasks/store.py`, `src/harness/agent_server/worker.py`):
  - Added `POST /api/v1/threads/{id}/runs/wait`, `GET /api/v1/threads/{id}/runs/{run_id}/join`, `Idempotency-Key` run deduplication, `multitask_strategy="rollback"`, run-level timeouts (`status="timeout"`), transient parent-run exponential-backoff retries (`retry_run`), and SSRF-validated completion webhooks with retries.
  - Added single-subtask inspection, cancellation, and retry endpoints (`GET`, `POST /cancel`, `POST /retry` on `/api/v1/threads/{id}/runs/{run_id}/subtasks/{task_id}`).
  - Added `POST /api/v1/threads/search`, `DELETE /api/v1/threads/{id}`, and `POST /api/v1/threads/{id}/state` (`state_update_only`).
  - Added `/api/v1/assistants` (`graph_id` registry seeded with `"orchestrator"`) and `/api/v1/crons` (5-field cron + `@every` / `@hourly` / `@daily` / `@weekly` parser, manual trigger, and background worker scheduler loop).
- **Observability** (`src/harness/agent_server/metrics.py`, `src/harness/agent_server/{app,worker}.py`):
  - Added Prometheus exposition endpoint `GET /metrics`, W3C `traceparent` header propagation middleware, and opt-in structured JSON logging (`LOG_JSON=true`) with `run_id`, `thread_id`, `task_id`, and `traceparent` context.
- **Standalone DAG & Optional Worker Confinement** (`src/harness/core/spawner.py`, `src/harness/filesystem/overlay.py`, `src/harness/subagents/worker.py`):
  - Added topological-wave `depends_on` DAG execution in standalone `OrchestratorAgent` mode and optional strict `/work/<task_id>` write confinement (`WORKER_CONFINE_TO_WORK_DIR`).
- **Tests** (`tests/unit/`, `tests/integration/test_agent_server_postgres_redis.py`): Added unit test coverage for all new and fixed subsystems and extended live Postgres/Redis integration tests to cover migrations, idempotency, `PostgresSubtaskStore`, parent park/resume, and SSE keepalive.

### Changed
- **Unified Durable Async Sub-Agents** (`src/harness/core/spawner.py`, `src/harness/agent_server/subtasks/{models,store}.py`, `src/harness/graph.py`, `src/harness/agent_server/worker.py`):
  - Backed `start_async_task`, `check_async_task`, `update_async_task`, `cancel_async_task`, and `list_async_tasks` on durable `agent_subtasks` inside `QueueWorker` (retaining `AsyncTaskManager` fallback in standalone mode) with automatic ingestion in `_init_and_ingest_node`.
  - Upgraded `QueueWorker._execute_subtask()` to stream `WorkerGraph` via `.astream(..., stream_mode=["updates", "custom"])`, forwarding live `subtask_progress` events to parent SSE streams.
- **Context Management, Prompt Caching & Planning** (`src/harness/graph.py`, `src/harness/orchestrator.py`, `src/harness/agent_server/worker.py`, `src/harness/subagents/worker.py`, `src/harness/tools/registry.py`, `src/harness/core/events.py`):
  - Separated static base `SystemMessage` (`messages[0]`) from per-turn dynamic context (`messages[1]`) for LLM prompt-cache stability.
  - Added `MAX_TOOL_OUTPUT_CHARS` soft head+tail truncation guard in `ToolRegistry.execute_outcome()` and oversized historical tool-message trimming in orchestrator and `WorkerGraph`.
  - Upgraded token estimation to prefer provider `usage_metadata.input_tokens` and account for system/tool schemas, Unicode/Bengali density, and multimodal blocks.
  - Aligned rolling summarization splits to `HumanMessage` turn boundaries, prevented mid-loop summarization thrash, capped summarizer transcript input, and archived compacted history to `/history/summary_<n>.md`.
  - Updated `recursion_limit` calculation (`* 3 + 5`), added graceful orchestrator wrap-up before hitting recursion caps, and emitted `todo_incomplete_warning` when finishing with unfinished `/todo.md` items.
- **Server-Side PostgreSQL Timestamps & Connection Hardening** (`src/harness/agent_server/queue/postgres.py`, `src/harness/agent_server/subtasks/store.py`, `src/harness/memory/checkpointer.py`, `src/harness/agent_server/pubsub/redis.py`):
  - Replaced client-computed expiry/backoff/heartbeat timestamps with Postgres server-side `NOW() + make_interval(secs => %s)` and `NOW() - make_interval(secs => %s)`.
  - Enabled `check=AsyncConnectionPool.check_connection`, `max_idle=300.0`, and `max_lifetime=1800.0` on Postgres connection pools.
  - Bounded Redis event replay lists (`LTRIM -max_buffer_events -1`) and added reconnect loops preserving `last_sent_seq`.
- **`WorkerGraph` Model Resolution** (`src/harness/subagents/worker.py`): Forwarded `.env` OpenAI/DeepSeek API keys in `_default_model_resolver` and removed hardcoded `temperature=0.0` for reasoning-model compatibility.
- **Docker Compose, Packaging & Documentation** (`docker/docker-compose.yml`, `pyproject.toml`, `README.md`, `docs/architecture/*.md`, `src/harness/{__init__,graph}.py`, `src/harness/prompts/system.md`):
  - Mounted `002_agent_subtasks.sql` and `003_mcp_and_server_upgrades.sql` in Postgres initdb, forwarded worker/subtask/auth/MCP/logging env vars, added `stop_grace_period: 40s`, scale-safe API port mapping, and worker healthcheck.
  - Added `sse-starlette>=2.0.0`, `cryptography>=42.0.0`, and `harness-migrate` script to `pyproject.toml`.
  - Standardized project naming to `"Custom AI Harness"`, removed stale `project_id` doc reference, and synchronized `README.md` and `docs/architecture/*.md`.
  - Deduplicated `FORBIDDEN_WORKER_TOOLS` into `src/harness/core/config.py` and `_should_use_postgres_redis` into `src/harness/agent_server/runtime.py`.

### Fixed
- **Non-Cancelling SSE Keepalive & Redis Sequence TTL** (`src/harness/agent_server/routers/runs.py`, `src/harness/agent_server/pubsub/redis.py`):
  - Replaced `asyncio.wait_for(sub_iter.__anext__(), ...)` with `asyncio.wait` reusing a single pending task so quiet runs exceeding `SSE_KEEPALIVE_S` never cancel or drop the Pub/Sub stream.
  - Extended active Redis `seq_key` TTL (`>= 86400s`, shortened on `end`) so quiet runs > 120s do not reset sequence numbers.
- **Queue Integrity, Deadlock Prevention & Recovery** (`src/harness/agent_server/queue/{postgres,memory}.py`, `src/harness/agent_server/subtasks/{dispatcher,recovery,store}.py`, `src/harness/agent_server/orchestration/aggregator.py`, `src/harness/agent_server/worker.py`):
  - Blocked `claim_next_run()` on threads with a parked `waiting_for_subtasks` run; preserved original queue priority and prevented retry `attempt` exhaustion on clean subtask resumes.
  - Enforced uniform `agent_threads -> agent_runs` lock ordering, wrapped Postgres lease claim + fencing increment in a savepoint, and protected DDL `setup()` with `pg_advisory_lock`.
  - Added durable `cancel_requested` polling on worker start/heartbeat and guarded `request_cancel` from marking busy threads `idle`.
  - Scoped multi-wave subtask aggregation by `batch_id`, deferred VFS conflict checks to live `base_files` on parent resume, reconciled stranded `waiting_for_subtasks` parents, and cancelled orphaned subtasks of failed/terminal parents.
  - Fixed `strict_resume` validation to allow valid single-interrupt dicts (e.g., `{"type": "approve"}`) while still rejecting unknown interrupt-ID map keys.
- **Persistent Memory Cost, Isolation & Reliability** (`src/harness/core/config.py`, `src/harness/memory/{manager,context}.py`):
  - Eliminated per-turn OpenAI re-embedding by defaulting `recall(..., track_access=False)` and storing optional access stats in unindexed `("memory_access_stats", ...)` (`index=False`).
  - Isolated Agent Memory per user (`("memory", "agent", user_id, agent_name)`).
  - Replaced ASCII-only tokenization with Unicode-aware tokenization supporting Bengali and non-Latin scripts.
  - Used store-level `filter={"category": ...}` when loading pinned preferences/instructions so they are never crowded out.
  - Made `consolidate()` atomic (validate and write replacement records before deleting old records, with rollback on failure).
- **Sub-Agent `GraphInterrupt` Propagation & `sql_agent` Reliability** (`src/harness/subagents/worker.py`, `src/harness/agent_server/worker.py`, `src/harness/core/spawner.py`, `src/harness/subagents/sql_agent/{__init__,config,database,schemas,agent/graph,agent/nodes}.py`, `src/harness/orchestrator.py`):
  - Propagated sub-agent `GraphInterrupt` / `__interrupt__` as `status="waiting"` instead of silent `"success"`.
  - Fixed `sql_agent` `_PROMPT_PATH`, injected shared `AsyncPostgresSaver` via `bind_checkpointer()`, disposed shared DB engine on shutdown, added `WORKER_MODEL`/API-key fallbacks while keeping `DB_URL` strictly isolated, removed Supavisor port-6543-incompatible `server_settings`, added `SET LOCAL statement_timeout` + `VIEW` + `SQL_AGENT_SCHEMAS` support to schema introspection, and propagated `status="error"` from `give_up_node`.
- **MCP Lifespan, Subprocess Cleanup & Result Rendering** (`src/harness/agent_server/app.py`, `src/harness/mcp/{connection,manager,results}.py`):
  - Fixed lifespan startup order so `persistence.store` is ready before `mcp_manager` initializes `BaseStoreTokenStorage`, and made `/ready` return `503` on database/broker errors.
  - Closed MCP clients explicitly on disconnect/shutdown to prevent `keep_alive=True` stdio subprocess leaks, disambiguated cross-server tool name collisions, and rendered `structured_content`-only responses as JSON.
- **Tool, VFS & Planning Edge Cases** (`src/harness/core/events.py`, `src/harness/filesystem/backend.py`, `src/harness/tools/{fs,mcp,registry}.py`, `src/harness/orchestrator.py`, `src/harness/subagents/registry.py`):
  - Fixed `parse_todo_counts()` to ignore checkboxes inside fenced Markdown code blocks and emitted `todo_updated` on `/todo.md` deletion.
  - Enforced Pydantic `args_schema` validation and safe boolean coercion (`"false"` -> `False`) in `ToolRegistry.execute_outcome()`.
  - Added no-op guard and replacement counts to `edit_file`, path-collision checks to `write_file`, and `initial_files` normalization in `OrchestratorAgent` and `QueueWorker`.
  - Blocked reserved `"orchestrator"` sub-agent registration and normalized triple-backtick docstring formatting in `src/harness/core/events.py`.

### Security
- **HITL Side-Effect & Single-Use Approval Hardening** (`src/harness/core/spawner.py`, `src/harness/mcp/{hitl,connection}.py`, `src/harness/tools/registry.py`):
  - Added pre-flight HITL authorization before executing any side-effecting tool in a multi-tool turn so `interrupt()` replay never duplicates earlier side effects.
  - Marked `"once"` HITL approvals as `consumed=True` immediately after execution so they are never reused.
- **MCP & Webhook Network/Secret Isolation** (`src/harness/mcp/auth.py`, `src/harness/agent_server/routers/{mcp,runs,crons}.py`, `src/harness/agent_server/worker.py`):
  - Blocked HTTP `stdio` server registration by default (`MCP_ALLOW_HTTP_STDIO=false`), blocked SSRF private/loopback/metadata URLs (`MCP_ALLOW_PRIVATE_URLS=false`), restricted `${ENV_VAR}` header templates to allowlisted prefixes (`MCP_ALLOWED_ENV_PREFIXES=MCP_`), added Fernet token encryption (`MCP_TOKEN_ENCRYPTION_KEY`), and guarded against headless OAuth browser redirects (`MCP_HEADLESS=true`).
- **VFS & SQL Guardrails** (`src/harness/core/paths.py`, `src/harness/subagents/sql_agent/database.py`):
  - Blocked percent-encoded host-prefix bypasses (e.g., `/%65tc/passwd`) in `normalize_vfs_path()`.
  - Blocked `pg_advisory_*` lock functions in `sql_agent` `validate_sql()`.

### Removed
- Removed unused `offload_threshold_chars` and `offload_preview_chars` settings (`src/harness/core/settings.py`).
- Removed unused `TaskSpec` (`src/harness/state.py`), stale `"spawn_subagent"` alias (`src/harness/core/spawner.py`), stray comment in `src/harness/tools/async_tasks.py`, misleading HITL docstring note on VFS `delete_file_tool`, empty `CHANGELOG.MD`, `tests/example.txt`, and `docker/.gitkeep`.
