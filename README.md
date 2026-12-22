# Custom AI Harness

Production-ready **Custom AI Harness** built on LangGraph, FastAPI, PostgreSQL (`pgvector`), Redis Pub/Sub, and MCP 2.0.

## Key Capabilities

- **Main Orchestrator & Context Management:** LangGraph `StateGraph` with prompt-cache-friendly static/dynamic system prompts, accurate token budgeting (`usage_metadata` + Unicode/multimodal support), safe turn-boundary rolling summarization archived to `/history/summary_<n>.md`, and graceful wrap-up before recursion caps.
- **In-Memory Virtual File System (VFS):** Thread-scoped copy-on-write `MemoryBackend` with `ls`, `glob`, `grep`, paginated `read_file`, `write_file`, `edit_file`, recursive `delete_file`, and isolated worker `OverlaySession`s (`/work/<task_id>/`).
- **Structured Planning (`/todo.md`):** Orchestrator-owned Markdown checklist (`write_todos`) with code-fence-safe progress parsing and incomplete-plan reminders.
- **3-Scope Persistent Memory:** Short-term checkpoints (`AsyncPostgresSaver`), User Long-Term Memory (`("memory", "user", user_id)`), and per-user Agent Memory (`("memory", "agent", user_id, agent_name)`) powered by `AsyncPostgresStore` + `openai:text-embedding-3-small`, semantic deduplication, similarity floor, automatic cap pruning, atomic consolidation, optional auto-extraction, and `/api/v1/memories` CRUD/GDPR endpoints.
- **Specialized Sub-Agents & Durable Orchestration:**
  - `general-purpose`, `researcher` (with optional Tavily `web_search`), and read-only self-healing `sql_agent` (isolated `DB_URL`).
  - Durable PostgreSQL-backed sync fan-out (`task`), DAG dependencies (`depends_on`), and crash-resilient background async sub-agents (`start_async_task` / `check` / `update` / `cancel` / `list`) with zero worker-pool deadlock and atomic single-resume guarantees.
- **Distributed MCP 2.0 Control Plane:** PostgreSQL-persisted servers/policies synced to all `QueueWorker` pods via Redis Pub/Sub (`harness:mcp:sync`), pre-flight HITL approval gates, SSRF & HTTP `stdio` security guards, Fernet token encryption, auto-reconnect, `reload_server`, and MCP Resources.
- **Production Distributed AgentServer:** Decoupled stateless FastAPI API plane + horizontally scalable `QueueWorker` containers with fencing-token leases, non-cancelling resumable SSE streams, `POST /runs/wait`, `GET /runs/{id}/join`, `Idempotency-Key`, run timeouts, transient parent retries, SSRF-guarded webhooks, durable crons, assistants registry, Bearer API-key/Admin auth, Prometheus `/metrics`, and structured JSON logging.

## Quick Start

```bash
# 1. Install dependencies using uv
uv sync

# 2. Apply database migrations (001-003 + LangGraph checkpointer/store setup)
uv run harness migrate

# 3. Start stateless API server and worker(s)
uv run harness api --host 0.0.0.0 --port 8000
uv run harness worker

# 4. Or start an interactive local chat session
uv run harness chat --user-id dev_user
```

### Docker Compose (Scaled API + Worker Fleet)

```bash
docker compose -f docker/docker-compose.yml up --build --scale api=2 --scale worker=3
```

## Architecture Documentation

- [Overview & VFS](docs/architecture/overview.md)
- [Orchestrator & Graph](docs/architecture/orchestrator-and-graph.md)
- [Tools & Registry](docs/architecture/tools-registry.md)
- [Sub-Agents & Spawner](docs/architecture/subagents-and-spawner.md)
- [Durable Sub-Agent Orchestration](docs/architecture/durable-subagent-orchestration.md)
- [Memory System](docs/architecture/memory-system.md)
- [MCP 2.0 Integration](docs/architecture/mcp-integration.md)
- [Distributed Agent Server](docs/architecture/agent-server.md)
- [Changelog](CHANGELOG.md)

## Testing

```bash
# Run full unit test suite
.venv/bin/pytest tests/unit -v

# Optional live PostgreSQL + Redis integration tests
RUN_LIVE_SERVER_TESTS=1 .venv/bin/pytest tests/integration/test_agent_server_postgres_redis.py -v
```
