# Sub-Agents & Spawner Architecture

The **Custom AI Harness** implements Deep Agents-style sub-agent delegation **without** LangGraph `Send` fan-out/fan-in boilerplate. All delegation runs through standard tools supporting:
- **Parallel & DAG Synchronous Execution (`task`)** — multiple sub-agents launched in one turn run concurrently (or in topological `depends_on` waves), backed by durable `SubtaskDispatcher` parking inside `QueueWorker` or `asyncio.gather` + `Semaphore` in standalone mode.
- **Non-Blocking Asynchronous Background Execution (`start_async_task` / `check` / `update` / `cancel` / `list`)** — backed by durable detached `agent_subtasks` inside `QueueWorker` and by `AsyncTaskManager` + `BaseStoreTaskStore` in standalone mode.

---

## 1. Two Sub-Agent Models (`src/harness/subagents/registry.py`)

| Type | Class | When to Use |
| :--- | :--- | :--- |
| **Declarative Sub-Agent** | `SubAgentSpec` | Custom `system_prompt`, `tools` allowlist, optional `model`, `response_format`, `max_steps`, `mcp_servers` / `mcp_policy` — executed by the shared compiled `WorkerGraph` |
| **Compiled Sub-Agent** | `CompiledSubAgentSpec` | Pre-compiled custom LangGraph `StateGraph` with its own state schema, nodes, and internal tools (supports optional `input_mapper`, `followup_mapper`, `output_mapper`) |

- `SubAgentRegistry` enforces `FORBIDDEN_WORKER_TOOLS` and rejects registering the reserved name `"orchestrator"`.

### Pre-Defined Sub-Agents & Dedicated Prompts

| Name | Type | Prompt File | Default Tools / Workflow | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `general-purpose` | `SubAgentSpec` | [`prompts/subagents/general_purpose.md`](../../src/harness/prompts/subagents/general_purpose.md) | `ls`, `glob`, `grep`, `read_file`, `write_file`, `edit_file`, `recall_memory`, `save_memory` | Isolated multi-step tasks and artifact generation |
| `researcher` | `SubAgentSpec` | [`prompts/subagents/researcher.md`](../../src/harness/prompts/subagents/researcher.md) | `ls`, `glob`, `grep`, `read_file`, `write_file`, `recall_memory`, `save_memory`, optional Tavily `web_search` | File/codebase investigation, web research, and concise synthesis |
| `sql_agent` | `CompiledSubAgentSpec` | [`prompts/subagents/sql_agent.md`](../../src/harness/prompts/subagents/sql_agent.md) | `fetch_schema -> generate_sql -> execute_sql (self-heal) -> summarize / give_up` | Read-only PostgreSQL schema inspection and self-healing SQL queries |

---

## 2. Compiled Stateful `WorkerGraph` (`src/harness/subagents/worker.py`)

Declarative `SubAgentSpec` workers run on a compiled LangGraph `StateGraph(WorkerState)` (`model <-> tools -> finalize`) with a `BaseCheckpointSaver`:

- **Context Isolation:** Workers do not see the parent orchestrator's conversation history—only the delegated `description`, optional preloaded `context_files`, and their scoped `<persistent_memory>` block (`("memory", "user", user_id)` read-only + `("memory", "agent", user_id, agent_name)` read/write).
- **Workspace Isolation:** Every tool step builds an `OverlaySession` over `base_files + accumulated delta`, defaulting relative paths to `/work/<task_id>/` and supporting optional strict write confinement (`WORKER_CONFINE_TO_WORK_DIR=true`).
- **Model Resolution:** `_default_model_resolver` forwards `.env` OpenAI/DeepSeek API keys without forcing hardcoded `temperature=0.0` (preserving compatibility with reasoning models).
- **HITL Interrupt Propagation:** If a worker triggers a LangGraph `GraphInterrupt` / `__interrupt__` (such as an MCP approval or elicitation gate), all runners (`run_worker_subtask`, `QueueWorker._execute_subtask`, `AsyncTaskManager`) surface `status="waiting"` with pending interrupt payloads instead of returning silent `"success"`.
- **Interrupt Recovery & Context Trimming:** `patch_dangling_tool_calls()` repairs incomplete tool calls after interruption, and `_model_node` trims oversized historical tool messages before model invocation.
- **Structured Output & Fault Isolation:** If `spec.response_format` is set, `_finalize_node` parses JSON output (falling back to `model.with_structured_output()`). `run_worker_subtask()` catches timeouts (`WORKER_TIMEOUT_S`) and runtime exceptions into `WorkerResult(status="timeout" | "failed")`.

---

## 3. Self-Healing SQL Sub-Agent (`src/harness/subagents/sql_agent/`)

Integrated as a `CompiledSubAgentSpec` (`SQL_SUBAGENT_SPEC`):

| File | Responsibility |
| :--- | :--- |
| [`config.py`](../../src/harness/subagents/sql_agent/config.py) | Frozen `SQLAgentSettings` loading dedicated read-only `DB_URL` (or `SQL_AGENT_DB_URL`, strictly isolated from Harness `DATABASE_URL`), LLM fallbacks (`WORKER_MODEL`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`), `SQL_AGENT_SCHEMAS`, pool limits, `max_attempts`, `row_limit`, `statement_timeout_ms` |
| [`database.py`](../../src/harness/subagents/sql_agent/database.py) | `sqlglot` PostgreSQL AST validator (strict `SELECT` / `WITH ... SELECT` allowlist blocking DDL/DML and dangerous functions such as `pg_sleep`, `dblink`, `pg_read_file`, `pg_advisory_*`), Supavisor port-6543-safe `AsyncEngine` pool + `dispose_shared_db_engine()` on shutdown, read-only transaction executor (`SET TRANSACTION READ ONLY` + `SET LOCAL statement_timeout`), and table+view schema introspection |
| [`schemas.py`](../../src/harness/subagents/sql_agent/schemas.py) | `AgentState` (`messages`, `question`, `db_schema`, `generated_sql`, `execution_error`, `query_result`, `iterations`, `final_answer`, `status`) and `SQLGeneration` |
| [`agent/nodes.py`](../../src/harness/subagents/sql_agent/agent/nodes.py) | Async nodes (`fetch_schema` with thread-level caching, `generate_sql` loading `prompts/subagents/sql_agent.md`, `execute_sql`, `summarize`, `give_up` propagating `status="error"`) |
| [`agent/graph.py`](../../src/harness/subagents/sql_agent/agent/graph.py) | `build_graph(..., checkpointer=...)` compiling the retry graph |
| [`__init__.py`](../../src/harness/subagents/sql_agent/__init__.py) | `LazySQLSubAgentRunnable` with `bind_checkpointer()` (injected with the shared `AsyncPostgresSaver` during `OrchestratorAgent` / `QueueWorker` startup) and `build_sql_subagent()` factory |

---

## 4. Spawner & Dual Execution Modes (`src/harness/core/spawner.py`)

```mermaid
flowchart LR
    INGEST["init_and_ingest (durable + standalone async ingest)"] --> ORCH["Orchestrator Model"]
    ORCH -->|"tool calls"| EXEC["execute_orchestrator_tool_calls"]
    EXEC -->|"1a. pre-flight HITL"| HITL["MCP HITL Gate"]
    EXEC -->|"1b. non-task tools"| SEQ["VFS, Planning, Memory, MCP, async_*"]
    EXEC -->|"2a. QueueWorker mode"| DISP["SubtaskDispatcher (agent_subtasks + interrupt park)"]
    EXEC -->|"2b. Standalone mode"| DAG["Topological depends_on Waves (asyncio.gather + Semaphore)"]
    SEQ --> MERGE["merge_worker_deltas + ToolMessages"]
    DISP --> MERGE
    DAG --> MERGE
    MERGE --> INGEST
    SEQ -.->|"QueueWorker detached"| SUBDB["agent_subtasks (detached=True)"]
    SEQ -.->|"Standalone fallback"| ATM["AsyncTaskManager + BaseStoreTaskStore"]
```

### Sync & DAG Execution (`execute_orchestrator_tool_calls`)
1. **Pre-Flight HITL:** Authorizes all MCP HITL calls across the turn before running any side-effecting tool so `interrupt()` resume does not re-execute earlier side effects.
2. **Non-Task Tools First:** Runs `write_file`, `save_memory`, `start_async_task`, etc., so same-turn file writes are visible to workers.
3. **Sync / DAG Fan-Out:**
   - Inside `QueueWorker`, routes `task` calls through `SubtaskDispatcher.dispatch_and_park()` (see [Durable Async Sub-Agent Orchestration](durable-subagent-orchestration.md)).
   - In standalone `OrchestratorAgent`, schedules `task` calls in topological `depends_on` waves bounded by `MAX_PARALLEL_SUBAGENTS`.
4. **VFS Delta Merging:** Merges worker deltas via `merge_worker_deltas()` (enforcing `assert_no_path_collision` and routing concurrent conflicts to `/work/<task_id>/conflicts/...`) and returns `ToolMessage`s in the original tool-call order.

### Unified Async Background Runtime
- **Distributed `QueueWorker` Mode:** `start_async_task`, `check_async_task`, `update_async_task`, `cancel_async_task`, and `list_async_tasks` are backed by durable `agent_subtasks` rows (`input["detached"]=True`), accounted under `DualConcurrencyScheduler`, and automatically ingested in `init_and_ingest` via `ingest_durable_detached_subtasks()`.
- **Standalone Fallback (`AsyncTaskManager` + `BaseStoreTaskStore`):** Outside `QueueWorker`, background tasks run on `thread_id = task_id` and persist records in `AsyncPostgresStore` (`index=False`), supporting `start`, `check`, `update` (`"interrupt"` / `"enqueue"`), `cancel`, `list`, and `ingest_completed()` / `make_ingest_async_node()`.
