# Tools & Registry

All agent capabilities in the **Custom AI Harness** are defined as Pydantic-validated LangChain tool schemas paired with session- and context-aware async executors inside `ToolRegistry`.

---

## 1. `ToolRegistry` Architecture (`src/harness/tools/registry.py`)

Rather than embedding runtime state directly inside global tool functions, every tool is split into:
1. **Schema (`BaseTool` + Pydantic `args_schema`)** — bound to the LLM via `model.bind_tools(...)`.
2. **Async Executor (`ToolBinding.executor`)** — invoked with `(args, session)` or `(args, session, ctx: ToolContext)` and returning `str` or `ToolOutcome(content, state_update, artifact, status)`.

### `ToolContext` & `ToolOutcome`
- `ToolContext` carries `run_ctx`, `state_files`, `async_tasks`, `approved_calls`, `settings`, `subagent_registry`, `task_manager`, `memory_manager`, `mcp_manager`, `subtask_dispatcher`, `parent_run_id`, `model_resolver`, `tool_call_id`, `agent_name`, and `preauthorized_hitl`.
- `ToolOutcome` carries text or multimodal `content`, structured `state_update` (`{"files": ...}`, `{"async_tasks": ...}`, `{"approved_calls": ...}`), optional `artifact` (e.g., MCP `structured_content`), and `status` (`"success" | "error"`). `ToolOutcome.to_tool_message()` preserves all fields cleanly into LangChain `ToolMessage`.

### Permission Enforcement (`FORBIDDEN_WORKER_TOOLS`), Validation & Truncation Guard
`FORBIDDEN_WORKER_TOOLS` is defined once in [`src/harness/core/config.py`](../../src/harness/core/config.py) (and re-exported by `ToolRegistry` and `SubAgentRegistry`) so sub-agent workers can never be assigned or invoke orchestrator-only tools:

```python
FORBIDDEN_WORKER_TOOLS = frozenset({
    "delete_file",
    "write_todos",
    "task",
    "start_async_task",
    "check_async_task",
    "update_async_task",
    "cancel_async_task",
    "list_async_tasks",
    "update_memory",
    "delete_memory",
    "consolidate_memories",
    "list_mcp_servers",
    "check_mcp_health",
    "refresh_mcp_tools",
})
```

- **Pydantic Schema Validation:** `ToolRegistry.execute_outcome()` validates tool arguments against each tool's Pydantic `args_schema` before execution and handles safe boolean coercion (`"false"` -> `False`).
- **Soft Tool-Output Truncation Guard:** Oversized text outputs exceeding `MAX_TOOL_OUTPUT_CHARS` (default `60000`) are head+tail truncated with guidance to use paginated `read_file(offset, limit)` instead of overflowing model context windows.

---

## 2. Complete Tool Catalogue

### A. Virtual Filesystem Tools (`src/harness/tools/fs.py`)

| Tool | Worker Allowed | Arguments | Description |
| :--- | :---: | :--- | :--- |
| `ls` | Yes | `path="/"`, `details=False` | List sorted live virtual file paths (or virtual dirs, sizes, timestamps, writers with `details=True`) |
| `glob` | Yes | `pattern`, `path="/"` | Match VFS paths using glob syntax (`*`, `?`, `**`) |
| `grep` | Yes | `pattern`, `path="/"`, `glob`, `output_mode`, `ignore_case`, `literal`, `max_results` | Search VFS files returning matching lines (`content`), paths (`files_with_matches`), or counts (`count`) |
| `read_file` | Yes | `path`, `offset=1`, `limit=200`, `line_numbers=True` | Paginated UTF-8 file reader with `cat -n` line numbers, long-line capping, and continuation hints |
| `write_file` | Yes | `path`, `content` | Create or overwrite a VFS file with path-collision guard (workers blocked from `/todo.md`) |
| `edit_file` | Yes | `path`, `old_text`, `new_text`, `replace_all=False` | Exact substring replacement with no-op guard (`old_text == new_text`) and replacement count |
| `delete_file` | **No** | `path`, `recursive=False` | Record VFS `Tombstone` deletion(s) (orchestrator-only; emits `todo_updated` if `/todo.md` deleted) |

Helpers: `get_orchestrator_fs_tools()`, `get_worker_fs_tools()`, `execute_fs_tool()`.

### B. Optional Web Search Tool (`src/harness/tools/web_search.py`)

| Tool | Worker Allowed | Arguments | Description |
| :--- | :---: | :--- | :--- |
| `web_search` | Yes (`researcher`) | `query`, `max_results=5`, `topic="general"`, `search_depth="basic"`, `include_answer=True` | Optional Tavily web search tool enabled automatically when `TAVILY_API_KEY` is configured |

### C. Planning Tool (`src/harness/tools/planning.py`)

| Tool | Worker Allowed | Arguments | Description |
| :--- | :---: | :--- | :--- |
| `write_todos` | **No** | `content` (`min_length=1`) | Create/update `/todo.md` Markdown checklist using `- [ ] ` (pending), `- [~] ` (in progress), and `- [x] ` (completed) |

- Guards against empty/whitespace content (`ValueError`) so existing plans are never accidentally wiped.
- Emits a format warning hint if `0` valid checklist items are parsed (ignoring fenced Markdown code blocks).
- Automatically triggers `todo_updated` stream events via `MemoryVFSSession.write_file("/todo.md", ...)`.

Helper: `get_planning_tools()`.

### D. Long-Term Memory Tools (`src/harness/tools/memory.py`)

| Tool | Worker Allowed | Arguments | Description |
| :--- | :---: | :--- | :--- |
| `save_memory` | Yes *(own `agent` scope only)* | `content`, `scope`, `category`, `key`, `tags`, `importance`, `agent_name` | Persist user or agent memory with Unicode noise filtering, semantic deduplication, and cap pruning |
| `recall_memory` | Yes *(`user` + own `agent`)* | `query`, `scopes`, `category`, `limit`, `agent_name` | Hybrid semantic (`pgvector`) + keyword/importance retrieval with similarity floor |
| `update_memory` | **No** | `memory_id_or_key`, `content`, `scope`, `tags`, `importance`, `agent_name` | Update an existing memory in place |
| `delete_memory` | **No** | `memory_id_or_key`, `scope`, `agent_name` | Remove an outdated or incorrect memory |
| `consolidate_memories` | **No** | `scope`, `agent_name` | Atomically deduplicate, merge overlapping entries, and prune overflow in a scope |

Helpers: `get_orchestrator_memory_tools()`, `get_worker_memory_tools()`.

### E. Sub-Agent Delegation Tools (`src/harness/tools/task.py` & `src/harness/tools/async_tasks.py`)

| Tool | Worker Allowed | Arguments | Description |
| :--- | :---: | :--- | :--- |
| `task` | **No** | `subagent_type`, `description`, `context_files`, `output_path`, `idempotency_key`, `depends_on` | Run an isolated sub-agent synchronously; multiple calls execute concurrently or in topological `depends_on` DAG waves |
| `start_async_task` | **No** | `subagent_type`, `description`, `context_files`, `output_path` | Launch a background sub-agent (durable `agent_subtasks` in `QueueWorker`, `AsyncTaskManager` in standalone) and return `task_id` |
| `check_async_task` | **No** | `task_id` | Inspect live `status`, `steps`, `last_action`, `files_changed`, and merge completed results |
| `update_async_task` | **No** | `task_id`, `message`, `strategy` | Steer or send follow-up instructions (`"interrupt"` or `"enqueue"`) |
| `cancel_async_task` | **No** | `task_id` | Stop a background sub-agent while preserving partial checkpointed files |
| `list_async_tasks` | **No** | `status_filter` | List tracked background tasks and their live statuses |

- `build_task_tool(registry)` and `build_start_async_task_tool(registry)` dynamically embed the catalog of registered sub-agents (`general-purpose`, `researcher`, `sql_agent`, plus custom sub-agents) into the tool descriptions.

### F. MCP Management Tools (`src/harness/tools/mcp.py`)

| Tool | Worker Allowed | Arguments | Description |
| :--- | :---: | :--- | :--- |
| `list_mcp_servers` | **No** | *(none)* | List configured MCP 2.0 servers, connection states, health, and discovered tool names |
| `check_mcp_health` | **No** | `server_name`, `live=True` | Probe connectivity, latency, and circuit-breaker state for one or all MCP servers |
| `refresh_mcp_tools` | **No** | `server_name`, `cache_mode="refresh"` | Force tool re-discovery and resync bindings into `ToolRegistry` |
