# Custom AI Harness Documentation

Technical architecture documentation for the **Custom AI Harness** built on LangGraph, LangChain, FastAPI, PostgreSQL (`pgvector`), Redis Pub/Sub, and MCP 2.0.

---

## Documentation Index

| Document | Scope |
| :--- | :--- |
| [Architecture Overview](architecture/overview.md) | Configuration boundary (`Settings` vs `RunContext`), `FORBIDDEN_WORKER_TOOLS`, LangGraph state schemas, In-Memory VFS & `OverlaySession`, path security, and custom event streaming |
| [Main Orchestrator & Graph](architecture/orchestrator-and-graph.md) | `prompts/system.md`, `build_harness_graph()`, prompt-cache-friendly static/dynamic `SystemMessage` split, rolling summarization with `/history/` archive, `OrchestratorAgent` facade, and `harness` CLI |
| [Tools & Registry](architecture/tools-registry.md) | `ToolRegistry`, `ToolContext` / `ToolOutcome`, Pydantic validation & soft truncation guard, and complete catalogue of VFS, Tavily `web_search`, Planning, Memory, Delegation, and MCP tools |
| [Memory System](architecture/memory-system.md) | 3-scope persistence (`AsyncPostgresSaver`, User Long-Term, per-user Agent Memory), `pgvector` embeddings, semantic deduplication, similarity floor, cap enforcement, atomic consolidation, auto-extraction, and `/api/v1/memories` GDPR REST API |
| [Sub-Agents & Spawner](architecture/subagents-and-spawner.md) | `SubAgentSpec` & `CompiledSubAgentSpec`, dedicated sub-agent prompts, stateful `WorkerGraph`, self-healing `sql_agent` on isolated `DB_URL`, parallel/DAG sync `task`, and unified durable async sub-agents |
| [MCP 2.0 Integration](architecture/mcp-integration.md) | Multi-server MCP 2.0 (`fastmcp`, `mcp`, `httpx2`), transports, auth/Fernet token storage, per-agent ACL, pre-flight HITL & elicitation, distributed PostgreSQL + Redis `harness:mcp:sync` control plane, health monitoring, and MCP Resources |
| [Distributed Agent Server](architecture/agent-server.md) | Stateless FastAPI API plane + horizontally scalable `QueueWorker` plane, PostgreSQL leases & fencing tokens, Redis Pub/Sub + non-cancelling SSE replay, Bearer Auth/RBAC, webhooks, crons, assistants, Prometheus `/metrics`, `harness-migrate`, and Docker Compose |
| [Durable Async Sub-Agent Orchestration](architecture/durable-subagent-orchestration.md) | Zero-deadlock parent parking (`waiting_for_subtasks`), isolated `subtask_thread_id` execution, wave-scoped `batch_id`, DAG validation & unlocking, fencing ack/nack + retry recovery, atomic single-resume, dual-level concurrency, and cascading cancellation |

---

## High-Level System Map

```mermaid
flowchart TB
    CLI["CLI & Entry Points (main.py: harness api | worker | migrate | chat)"]
    API["Stateless API Server (agent_server/app.py + runtime.py + auth.py + metrics.py)"]
    ROUTERS["REST & SSE Routers (threads, runs, mcp, memories, assistants, crons)"]
    PG["PostgreSQL + pgvector (migrations 001-003, Checkpointer, Store, Queue, Subtasks, MCP Store, Crons)"]
    REDIS["Redis Pub/Sub (wake, run events/control, subtask events/control, harness:mcp:sync)"]
    WORKER["QueueWorker Fleet (agent_server/worker.py + DualConcurrencyScheduler + RecoverySweeper)"]
    ORCH["Main Orchestrator (graph.py + orchestrator.py + prompts/system.md)"]
    CORE["Core Layer (core/settings.py, core/config.py, core/paths.py, core/events.py, core/spawner.py)"]
    VFS["In-Memory VFS (filesystem/backend.py + overlay.py)"]
    TOOLS["ToolRegistry (fs, web_search, planning, memory, task, async_tasks, mcp)"]
    SUB["Sub-Agents (general-purpose, researcher, sql_agent, WorkerGraph)"]
    MEM["Memory Layer (AsyncPostgresSaver, AsyncPostgresStore, MemoryManager, MemoryContextBuilder)"]
    MCP["MCP 2.0 Layer (MCPManager, MCPServerConnection, HITLGate, AccessController, MCPConfigStore)"]

    CLI --> API
    CLI --> WORKER
    CLI --> ORCH
    API --> ROUTERS
    ROUTERS --> PG
    ROUTERS --> REDIS
    PG <--> WORKER
    REDIS <--> WORKER
    WORKER --> ORCH
    ORCH --> CORE
    CORE --> VFS
    CORE --> TOOLS
    CORE --> SUB
    CORE --> MEM
    CORE --> MCP
    MEM --> PG
    MCP --> PG
    MCP --> REDIS
```

---

## Key Environment Variables (`.env`)

### Core Models, Persistence & Context

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DATABASE_URL` / `SUPABASE_DB_URI` | `None` | PostgreSQL connection URI for checkpointer, memory store, durable queue, subtasks, MCP store, and crons |
| `DB_POOL_MAX_SIZE` | `10` | Maximum `psycopg_pool.AsyncConnectionPool` connections |
| `DB_URL` / `SQL_AGENT_DB_URL` | Required for `sql_agent` | Dedicated read-only PostgreSQL URL exclusively for `sql_agent` (strictly isolated from `DATABASE_URL`) |
| `SQL_AGENT_SCHEMAS` | `"public"` | Comma-separated schemas inspected by `sql_agent` |
| `ORCHESTRATOR_MODEL` | `"openai:gpt-4.1"` | Main orchestrator chat model (`provider:model`) |
| `WORKER_MODEL` | `"openai:gpt-4.1-mini"` | Default sub-agent worker chat model |
| `SUMMARY_MODEL` | `"openai:gpt-4.1-mini"` | Rolling history summarization model |
| `OPENAI_API_KEY` | `None` | OpenAI API key for chat models and `openai:text-embedding-3-small` embeddings |
| `DEEPSEEK_API_KEY` | `None` | DeepSeek API key for DeepSeek models |
| `TAVILY_API_KEY` | `None` | Enables optional Tavily `web_search` tool for `researcher` and orchestrator |
| `VFS_BACKEND` | `"memory"` | In-memory VFS backend only (`Literal["memory"]`) |
| `MAX_TOOL_OUTPUT_CHARS` | `60000` | Soft head+tail truncation threshold for oversized tool outputs |
| `SUMMARY_TRIGGER_TOKENS` | `12000` | Token threshold triggering safe turn-boundary rolling summarization |
| `SUMMARY_KEEP_MESSAGES` | `8` | Target recent messages preserved during summarization |
| `ORCHESTRATOR_RECURSION_LIMIT` | `50` | Orchestrator turn-cycle limit (graph ceiling `limit * 3 + 5` with graceful wrap-up) |
| `WORKER_RECURSION_LIMIT` | `25` | Sub-agent worker step limit (graph ceiling `limit * 3 + 5`) |
| `WORKER_TIMEOUT_S` | `180.0` | Timeout in seconds for a single worker execution |
| `WORKER_CONFINE_TO_WORK_DIR` | `false` | Optional strict confinement of worker writes to `/work/<task_id>/` |

### Persistent Memory

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `MEMORY_BACKEND` | `"auto"` | `"auto"`, `"postgres"`, or `"memory"` |
| `MEMORY_EMBEDDING_MODEL` | `"openai:text-embedding-3-small"` | Vector embedding model for `AsyncPostgresStore` |
| `MEMORY_EMBEDDING_DIMS` | `1536` | Embedding vector dimensionality |
| `MEMORY_MAX_CONTEXT_CHARS` | `4000` | Character budget for `<persistent_memory>` prompt injection |
| `MEMORY_MAX_ITEMS_PER_SCOPE` | `100` | Automatic capacity limit per scope (enforced on write and consolidation) |
| `MEMORY_DEDUP_SIMILARITY_THRESHOLD` | `0.85` | Similarity threshold for Jaccard and vector deduplication |
| `MEMORY_MIN_RECALL_SCORE` | `0.35` | Minimum vector similarity floor during semantic recall |
| `AUTO_EXTRACT_MEMORIES` | `false` | Optional post-turn automatic memory extraction hook |

### Sub-Agents & Async Concurrency

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `MAX_PARALLEL_SUBAGENTS` | `4` | Concurrency cap for standalone parallel sync `task` waves |
| `MAX_CONCURRENT_ASYNC_TASKS` | `4` | Per-thread cap for active background async sub-agents |
| `ASYNC_TASK_TIMEOUT_S` | `1800.0` | Timeout in seconds for background async tasks |
| `ASYNC_UPDATE_STRATEGY` | `"interrupt"` | Default strategy for `update_async_task` (`"interrupt"` or `"enqueue"`) |
| `N_JOBS_PER_WORKER` | `10` | Unified concurrency cap per `QueueWorker` (`active_runs + active_subtasks`) |
| `MAX_SUBAGENTS_PER_RUN` | `5` | Maximum concurrently running durable subtasks per `parent_run_id` |
| `SUBTASK_LEASE_TTL_S` | `30.0` | Lease TTL for a claimed durable subtask |
| `SUBTASK_HEARTBEAT_INTERVAL_S` | `10.0` | Heartbeat renewal interval for active subtasks |
| `SUBTASK_RECOVERY_INTERVAL_S` | `5.0` | Sweeper interval for expired leases, stranded parents, and orphan subtasks |
| `SUBTASK_MAX_ATTEMPTS` | `3` | Retry limit for transient subtask errors / crashed workers |
| `SUBTASK_RETRY_BASE_DELAY_S` / `SUBTASK_RETRY_MAX_DELAY_S` | `2.0` / `60.0` | Jittered exponential retry backoff bounds |

### MCP 2.0 & Security

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `MCP_CONFIG_PATH` | `None` | Optional JSON file path loaded at startup |
| `MCP_HITL_DEFAULT_MODE` | `"destructive"` | Default HITL gate mode (`"never"`, `"destructive"`, `"non_readonly"`, `"always"`) |
| `MCP_MAX_TOOLS_PER_TURN` | `24` | Query-aware cap on MCP tools bound per turn |
| `MCP_TOOL_TIMEOUT_S` / `MCP_CONNECT_TIMEOUT_S` | `60.0` / `30.0` | Per-call execution and connection timeouts |
| `MCP_HEALTH_CHECK_INTERVAL_S` | `60.0` | Background health probe interval (`0` disables periodic checks) |
| `MCP_ALLOW_HTTP_STDIO` | `false` | Blocks HTTP registration of `stdio` servers by default |
| `MCP_ALLOW_PRIVATE_URLS` | `false` | Blocks SSRF targets (loopback, RFC1918, link-local, metadata IPs) |
| `MCP_ALLOWED_ENV_PREFIXES` | `"MCP_"` | Comma-separated allowlist prefixes for `${ENV_VAR}` header interpolation |
| `MCP_TOKEN_ENCRYPTION_KEY` | `None` | Optional Fernet key encrypting OAuth tokens in `BaseStoreTokenStorage` |
| `MCP_HEADLESS` | `true` | Disables interactive browser redirects in container deployments |

### AgentServer, Auth & Observability

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `AGENT_SERVER_BACKEND` | `"auto"` | `"auto"`, `"postgres_redis"`, or `"memory"` |
| `REDIS_URL` | `None` | Redis URL for wake signals, SSE replay/Pub/Sub, cancel control, and MCP sync |
| `HARNESS_AUTH_MODE` | `"auto"` | `"auto"` (enforced when keys configured), `"api_key"`, or `"disabled"` |
| `HARNESS_API_KEYS` / `HARNESS_ADMIN_API_KEYS` | `None` | Comma-separated Bearer/`X-API-Key` entries (`key`, `user_id:key`, `user_id:key:role`) |
| `CORS_ALLOWED_ORIGINS` | `""` | Optional comma-separated allowed CORS origins |
| `RATE_LIMIT_RPM` | `0` | Optional sliding-window requests-per-minute limit (`0` disables) |
| `QUEUE_LEASE_TTL_S` / `QUEUE_POLL_INTERVAL_S` | `30.0` / `2.0` | Run lease TTL and fallback worker poll interval |
| `RESUMABLE_STREAM_TTL_SECONDS` / `SSE_KEEPALIVE_S` | `120` / `15.0` | SSE replay buffer TTL and non-cancelling keepalive interval |
| `DEFAULT_DURABILITY` | `"async"` | Default LangGraph checkpoint durability (`"async"`, `"sync"`, `"exit"`) |
| `RUN_TIMEOUT_S` / `RUN_RETRY_BASE_DELAY_S` | `None` / `2.0` | Optional per-run execution timeout and transient parent retry base delay |
| `CRON_POLL_INTERVAL_S` / `WEBHOOK_TIMEOUT_S` | `15.0` / `10.0` | Cron scheduler polling interval and completion webhook HTTP timeout |
| `WORKER_SHUTDOWN_GRACE_S` / `WORKER_HEARTBEAT_INTERVAL_S` / `WORKER_STALE_HEARTBEAT_S` | `30.0` / `10.0` / `45.0` | Worker shutdown drain timeout and liveness heartbeat thresholds |
| `HARNESS_LOG_JSON` | `false` | Enables structured JSON logging with `run_id`, `thread_id`, `task_id`, `traceparent` |

---

## Repository Layout & Verification

- **Database Migrations (`migrations/`):** `001_agent_server_queue.sql` (threads, runs, leases, workers), `002_agent_subtasks.sql` (durable subtasks, `batch_id`, `cancel_requested`), `003_mcp_and_server_upgrades.sql` (`mcp_servers`, `mcp_agent_policies`, `mcp_worker_health`, `agent_crons`, `webhook_url`, `idempotency_key`).
- **CLI Entry Points (`pyproject.toml`):** `harness` (`api | worker | migrate | chat`), `harness-api`, `harness-worker`, `harness-migrate`.
- **Docker Deployment (`docker/`):** Single shared image (`Dockerfile`) running stateless `api` and scalable `worker` services (`docker-compose.yml`).
- **Test Suites (`tests/`):** 81 unit tests across `tests/unit/` plus optional live PostgreSQL + Redis integration tests in `tests/integration/test_agent_server_postgres_redis.py` (`RUN_LIVE_SERVER_TESTS=1`).
