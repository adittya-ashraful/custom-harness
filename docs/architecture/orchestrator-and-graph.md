# Main Orchestrator, Graph, System Prompt & CLI

The top-level orchestration layer wires all **Custom AI Harness** subsystems together into a single compiled LangGraph workflow, an async Python facade (`OrchestratorAgent`), and a unified command-line interface (`harness`).

---

## 1. File Responsibilities

| File | Responsibility |
| :--- | :--- |
| [`src/harness/prompts/system.md`](../../src/harness/prompts/system.md) | Comprehensive General-Purpose AI Assistant system prompt covering reasoning discipline, `/todo.md` planning, in-memory VFS hygiene (`ls`, `glob`, `grep`, paginated `read_file`, `/history/` archives), persistent `user`/`agent` memory, sync/async sub-agent delegation (`{{subagent_catalog}}`), Tavily `web_search`, MCP 2.0 tools, multimodal results, and HITL safety. |
| [`src/harness/graph.py`](../../src/harness/graph.py) | `build_harness_graph(...)` and `load_system_prompt(...)` implementing the compiled `StateGraph(HarnessState)` with prompt-cache separation, accurate token estimation, turn-boundary rolling summarization, graceful recursion wrap-up, and optional post-turn memory extraction. |
| [`src/harness/orchestrator.py`](../../src/harness/orchestrator.py) | `OrchestratorAgent` async lifecycle facade (`startup`/`shutdown`, `ainvoke`, `aresume`, `astream`, `get_state`, `get_files`, `get_todos`), `initial_files` path normalization, shared checkpointer injection into `sql_agent`, and `OrchestratorRunResult`. |
| [`src/harness/main.py`](../../src/harness/main.py) | Unified `argparse` CLI (`harness api`, `harness worker`, `harness migrate`, `harness chat`). |

---

## 2. Graph Topology (`build_harness_graph`)

```mermaid
flowchart TD
    START((START)) --> init["init_and_ingest (VFS guard + durable & in-memory async ingest)"]
    init --> summarize["maybe_summarize (HumanMessage-boundary compaction + /history/ archive)"]
    summarize --> model["orchestrator_model (Static SystemMessage 0 + Dynamic SystemMessage 1 + unified tools)"]
    model -->|"tool_calls"| tools["orchestrator_tools (Pre-flight HITL + native/MCP/sub-agent execution)"]
    model -->|"final answer (+ optional auto-extract & todo check)"| END((END))
    tools --> summarize
```

### Node Highlights
- **`init_and_ingest`:**
  - Enforces `BackendMismatchError` against `settings.vfs_backend` (`"memory"`).
  - Ingests completed durable detached subtasks via `ingest_durable_detached_subtasks()` (in `QueueWorker` mode) and completed in-process background tasks via `AsyncTaskManager.ingest_completed()` (in standalone mode), merging VFS deltas safely.
- **`maybe_summarize`:**
  - Estimates conversation tokens using provider `usage_metadata.input_tokens` when available, plus system prompt/tool schema overhead, Unicode/Bengali density adjustments, and multimodal content weight.
  - Compacts older messages into `state["summary"]` via `RemoveMessage` when exceeding `settings.summary_trigger_tokens` (default `12000`), aligning splits strictly on `HumanMessage` turn boundaries so no `AIMessage(tool_calls=...)` is orphaned and mid-loop summarization thrashing is avoided.
  - Caps summarizer input transcript length and archives compacted full transcripts to `/history/summary_<n>.md` in VFS.
- **`orchestrator_model`:**
  - **Prompt-Cache Stability:** Places the static base prompt (`prompts/system.md` + `SubAgentRegistry.format_agent_catalog()`) in `SystemMessage[0]` and per-turn dynamic context (`<conversation_summary>`, `<active_plan>`, `<background_tasks>`, `<mcp_servers>`, `<persistent_memory>`) in a separate `SystemMessage[1]` so LLM prompt-cache prefixes remain byte-identical across turns.
  - Repairs dangling tool calls (`patch_dangling_tool_calls`), trims oversized historical tool messages, and binds unified native + query-selected MCP tools.
  - Enforces a graceful wrap-up step before reaching the graph recursion ceiling (`max(25, orchestrator_recursion_limit * 3 + 5)`), emits `todo_incomplete_warning` if finishing with pending/in-progress `/todo.md` items, and optionally runs post-turn `AUTO_EXTRACT_MEMORIES`.
- **`orchestrator_tools`:**
  - Runs pre-flight HITL authorization across all MCP tool calls in the turn before executing side effects.
  - Dispatches native/MCP tools and sync `task` calls (via `SubtaskDispatcher` parking in `QueueWorker`, or topological-wave `depends_on` DAG execution in standalone mode) while allowing LangGraph `GraphInterrupt` (MCP HITL approval, MCP 2.0 elicitation, or durable subtask parking) to pause cleanly.

---

## 3. Per-Run Context (`RunContext`)

Per-run configuration accepts strictly `thread_id` and `user_id` (`ALLOWED_CONFIGURABLE_KEYS = frozenset({"thread_id", "user_id"})`), matching the 3-scope memory design:
- Short-Term checkpoints by `thread_id`
- User Long-Term Memory by `("memory", "user", user_id)`
- Agent Memory by `("memory", "agent", user_id, agent_name)`

---

## 4. Usage Examples (Python API & CLI)

### Standalone Python API

```python
from harness import OrchestratorAgent

async with OrchestratorAgent() as agent:
    result = await agent.ainvoke(
        "Research our workspace notes and summarize key takeaways.",
        thread_id="session_01",
        user_id="ashraful",
    )
    if result.interrupted:
        result = await agent.aresume(
            {"action": "approve"},
            thread_id="session_01",
            user_id="ashraful",
        )
    print(result.response)
```

### CLI Commands (`src/harness/main.py`)

```bash
harness migrate                            # Apply migrations 001-003 + LangGraph setup
harness api --host 0.0.0.0 --port 8000     # Start stateless FastAPI AgentServer
harness worker                             # Start scalable QueueWorker process
harness chat --user-id alice               # Interactive local chat REPL
harness chat --user-id alice -m "Hello"    # Single-turn CLI invocation
```
