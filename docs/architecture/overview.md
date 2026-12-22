# Architecture Overview

This document covers the foundational layers of the **Custom AI Harness**: configuration boundaries, shared policy constants, LangGraph state schemas, the sandboxed In-Memory Virtual File System (VFS), and custom event streaming.

---

## 1. Configuration Separation (`core/settings.py` vs `core/config.py`)

The Harness enforces a strict security boundary between **developer-controlled startup configuration** and **caller-controlled per-run identity**:

| Layer | Module | Mutability | Allowed Inputs |
| :--- | :--- | :--- | :--- |
| **Deployment Settings** | [`src/harness/core/settings.py`](../../src/harness/core/settings.py) (`Settings`) | `frozen=True` (loaded once from env / `.env`) | Model IDs, concurrency/recursion limits, timeouts, DB URI (`SUPABASE_DB_URI` / `DATABASE_URL`), memory/MCP/auth/server settings, API keys |
| **Per-Run Config** | [`src/harness/core/config.py`](../../src/harness/core/config.py) (`RunContext`) | `frozen=True, slots=True` | **Only** `thread_id` and `user_id` from `RunnableConfig["configurable"]` |

### Key Safety Guarantees & Shared Constants
- `extract_run_context()` ignores and logs warnings for any unsupported caller-supplied keys (e.g., `vfs_backend`) while permitting internal LangGraph Pregel prefixes (`__pregel`, `checkpoint_`, `langgraph_`).
- `validate_safe_identifier()` enforces `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` (max 64 chars), blocking empty strings, `..`, `/`, `\`, and NUL bytes.
- `_validate_postgres_uri()` validates `postgresql://` / `postgres://` syntax and rejects unescaped `@` characters in credentials.
- `RunContext` provides namespace helpers:
  - `user_memory_namespace`: `("memory", "user", self.user_id)`
  - `agent_memory_namespace(agent_name)`: `("memory", "agent", self.user_id, clean_agent)` (per-user isolated)
- `FORBIDDEN_WORKER_TOOLS` is defined once in [`core/config.py`](../../src/harness/core/config.py) and re-exported by both `ToolRegistry` and `SubAgentRegistry` as the single source of truth blocking workers from orchestrator-only tools (`delete_file`, `write_todos`, `task`, `*_async_task*`, `update_memory`, `delete_memory`, `consolidate_memories`, `list_mcp_servers`, `check_mcp_health`, `refresh_mcp_tools`).

---

## 2. Graph State Schemas (`src/harness/state.py`)

### `HarnessState` (Top-Level Orchestrator State)

| Field | Type & Reducer | Purpose |
| :--- | :--- | :--- |
| `messages` | `Annotated[list[AnyMessage], add_messages]` | Conversation history (checkpointed per `thread_id`) |
| `files` | `Annotated[dict[str, VFSRecord], merge_files]` | In-state Virtual File System dictionary |
| `summary` | `str` | Running conversation summary for context compaction |
| `vfs_backend` | `Literal["memory"] \| None` | Enforces memory-only VFS backend consistency (`BackendMismatchError` on mismatch) |
| `approved_calls` | `list[dict[str, Any]]` | Human-in-the-loop approved tool call records (`"once"` records marked `consumed=True`) |
| `async_tasks` | `Annotated[dict[str, AsyncTaskRecord], merge_async_tasks]` | Dedicated channel for tracked background sub-agents (survives message compaction) |

### Sub-Agent State & Transfer Schemas
- `WorkerState`: Isolated state for declarative `WorkerGraph` executions (`task_id`, `subagent_type`, `description`, `context_files`, `output_path`, `base_files`, `delta`, `messages`, `steps`, `max_steps`, `final_summary`, `structured`).
- `SubTask`: Materialized sub-task payload passed to workers (`task_id`, `tool_call_id`, `subagent_type`, `description`, `context_files`, `output_path`, `base_files`).
- `WorkerResult`: Structured return value from worker execution (`task_id`, `tool_call_id`, `subagent_type`, `status` in `"success" | "failed" | "timeout" | "waiting"`, `summary`, `delta`, `structured`, `interrupts`, `error`).

### Tombstone Pattern for VFS Deletions
Because LangGraph state reducers merge dictionaries (`{**left, **right}`), deleting a key with `del files[path]` cannot propagate deletions across state updates. Instead:
- Live files are stored as `FileEntry` (`content`, `updated_at`, `writer`).
- Deletions are stored as `Tombstone` (`deleted=True`, `deleted_at`, `writer`).
- Type guards `is_live_file()` and `is_tombstone()` filter live records deterministically.

---

## 3. Sandboxed Virtual File System (`src/harness/filesystem/`)

The VFS operates exclusively in checkpointed graph state (`Literal["memory"]`), with zero host disk exposure.

| Component | File | Responsibility |
| :--- | :--- | :--- |
| **Protocols** | [`filesystem/base.py`](../../src/harness/filesystem/base.py) | `VFSSession` and `VFSBackend` protocols |
| **Memory Backend** | [`filesystem/backend.py`](../../src/harness/filesystem/backend.py) | `MemoryBackend` and copy-on-write `MemoryVFSSession` (`ls`, `ls_detailed`, `glob`, `grep`, `exists`, `read_file`, `write_file`, `edit_file`, `delete_file`, `snapshot`) |
| **Worker Overlay** | [`filesystem/overlay.py`](../../src/harness/filesystem/overlay.py) | `OverlaySession` subclass for isolated sub-agents |
| **Path Security** | [`core/paths.py`](../../src/harness/core/paths.py) | `normalize_vfs_path`, `resolve_scoped_state_path`, `assert_no_path_collision`, `PathTraversalError` |

### Path & Worker Isolation Rules
- `normalize_vfs_path()` decodes nested percent-encoding (up to 3 rounds), rejects `..`, backslashes, control/NUL chars, `//`, Windows drive prefixes, and reserved host prefixes (`/etc`, `/proc`, `/home`, `/tmp`, etc.) even when percent-encoded.
- `MemoryVFSSession.write_file()` calls `assert_no_path_collision()` so a file cannot collide with an existing directory prefix or vice versa.
- `OverlaySession` gives every sub-agent:
  - Copy-on-write isolation over a frozen `base_files` snapshot (never mutates shared state directly).
  - Default relative path scoping to `/work/<task_id>/`.
  - Optional strict write confinement (`WORKER_CONFINE_TO_WORK_DIR=true` / `confine_writes=True`) restricting writes to `/work/<task_id>/` plus an optional explicit `allowed_output_path`.
  - Session-layer defense-in-depth blocking writes/edits to `/todo.md` (`PathTraversalError`) and blocking `delete_file` (`PermissionError`).

---

## 4. Custom Event Streaming (`src/harness/core/events.py`)

`emit_custom_event(event_name, data, ...)` publishes structured JSON payloads to LangGraph's `get_stream_writer()` (safely no-oping when outside a stream context).

- **Automatic Sub-Agent Attribution:** `bind_event_context(task_id, role, batch_id, ns)` uses `contextvars.ContextVar` so every file or progress event emitted inside a worker is automatically tagged with that worker's metadata.
- **Code-Fence-Safe Todo Progress Parsing:** `parse_todo_counts(content)` ignores fenced Markdown code blocks (backtick or tilde fences) and counts `completed` (`- [x]`), `in_progress` (`- [~]`), `pending` (`- [ ]`), and `total` items whenever `/todo.md` is written, edited, or deleted.
- **Standard Events Emitted:** `file_written`, `file_edited`, `file_deleted`, `todo_updated`, `todo_incomplete_warning`, `subagent_started`, `subagent_progress`, `subagent_completed`, `subagent_failed`, `subagent_rejected`, `subagent_interrupted`, `subtask_progress`, `subtask_interrupted`, `async_task_started`, `async_task_completed`, `memory_saved`, `memory_updated`, `memory_deleted`.
