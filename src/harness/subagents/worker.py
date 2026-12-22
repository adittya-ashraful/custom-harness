"""Compiled stateful WorkerGraph and isolated sub-agent runner."""

from __future__ import annotations

import asyncio
import ctypes
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from harness.core.config import RunContext, extract_run_context
from harness.core.events import bind_event_context, emit_custom_event, reset_event_context
from harness.core.paths import (
    PathTraversalError,
    assert_no_path_collision,
    normalize_vfs_path,
    resolve_scoped_state_path,
)
from harness.core.settings import Settings
from harness.filesystem.overlay import OverlaySession
from harness.memory.context import MemoryContextBuilder, inject_memory_into_system_prompt
from harness.state import (
    SubTask,
    VFSRecord,
    WorkerResult,
    WorkerState,
    is_live_file,
    is_tombstone,
    merge_files,
)
from harness.subagents.registry import (
    CompiledSubAgentSpec,
    SubAgentRegistry,
    SubAgentSpec,
    get_subagent_registry,
)
from harness.tools.registry import ToolContext

logger = logging.getLogger(__name__)
ModelResolver = Callable[[str], BaseChatModel]


def _interrupt_thread(thread_id: int | None, exc_type: type[BaseException] = TimeoutError) -> bool:
    """Best-effort asynchronous exception injection into a timed-out sync worker thread."""
    if thread_id is None:
        return False
    try:
        res = ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(thread_id),
            ctypes.py_object(exc_type),
        )
        if res > 1:
            # Guard against affecting multiple threads per CPython C-API contract.
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread_id), None)
            return False
        return res == 1
    except Exception:
        return False


async def _run_sync_runnable_with_timeout(
    runnable: Any,
    compiled_input: dict[str, Any],
    run_cfg: dict[str, Any],
    *,
    timeout_s: float,
) -> Any:
    """Run a synchronous runnable's `invoke()` in a dedicated daemon thread with cooperative + async timeout."""
    loop = asyncio.get_running_loop()
    future: asyncio.Future[Any] = loop.create_future()
    cancel_event = threading.Event()

    thread_cfg = dict(run_cfg)
    thread_cfg["configurable"] = {
        **dict(run_cfg.get("configurable") or {}),
        "_cancel_event": cancel_event,
    }

    def _runner() -> None:
        try:
            res = runnable.invoke(compiled_input, thread_cfg)
            if not future.done():
                loop.call_soon_threadsafe(future.set_result, res)
        except BaseException as exc:
            if not future.done():
                loop.call_soon_threadsafe(future.set_exception, exc)

    worker_thread = threading.Thread(
        target=_runner,
        name=f"harness-sync-worker-{uuid.uuid4().hex[:8]}",
        daemon=True,
    )
    worker_thread.start()

    try:
        return await asyncio.wait_for(future, timeout=timeout_s)
    except (asyncio.TimeoutError, TimeoutError):
        cancel_event.set()
        if worker_thread.is_alive():
            _interrupt_thread(worker_thread.ident, TimeoutError)
        raise


def _default_model_resolver(model_name: str, settings: Settings | None = None) -> BaseChatModel:
    """Instantiate a chat model from `provider:model` notation with configured API keys."""
    kwargs: dict[str, Any] = {}
    if settings is not None:
        if model_name.startswith("openai:") and settings.openai_api_key is not None:
            kwargs["api_key"] = settings.openai_api_key.get_secret_value()
        elif model_name.startswith("deepseek:") and settings.deepseek_api_key is not None:
            kwargs["api_key"] = settings.deepseek_api_key.get_secret_value()
    return init_chat_model(model_name, **kwargs)


def _extract_message_text(msg: AnyMessage) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def _parse_structured_output(
    raw_text: str,
    schema: type[BaseModel],
) -> dict[str, Any] | None:
    """Attempt to parse structured output from raw final response text."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        parsed = schema.model_validate_json(cleaned)
        return parsed.model_dump()
    except Exception:
        return None


def _build_worker_system_message(
    spec: SubAgentSpec,
    task_id: str,
    output_path: str = "",
) -> SystemMessage:
    """Assemble the isolated system prompt for a worker sub-agent."""
    default_dir = f"/work/{task_id}"
    sys_parts = [
        spec.system_prompt.strip(),
        (
            f"\n## Isolated Workspace Environment\n"
            f"- Sub-agent type: `{spec.name}`\n"
            f"- Task ID: `{task_id}`\n"
            f"- Default working directory for relative paths: `{default_dir}`\n"
            f"- Restrictions: `/todo.md`, `delete_file`, and spawning sub-agents are forbidden."
        ),
    ]
    if output_path:
        sys_parts.append(
            f"- Target output path: `{output_path}` "
            "(write your primary artifact to this path before finishing)."
        )
    if spec.response_format is not None:
        schema_json = json.dumps(spec.response_format.model_json_schema(), indent=2)
        sys_parts.append(
            f"\n## Required Output Schema\n"
            f"Your final response MUST be valid JSON matching this schema:\n```json\n{schema_json}\n```"
        )
    return SystemMessage(content="\n".join(sys_parts))


def patch_dangling_tool_calls(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Repair AIMessage tool_calls with strict adjacent ToolMessage matching.

    Every `AIMessage` containing `tool_calls` must be immediately followed by a
    contiguous block of matching `ToolMessage` responses before any subsequent
    `HumanMessage`, `AIMessage`, or `SystemMessage`. Any missing tool_call_id in
    that contiguous block receives a synthetic interrupted `ToolMessage`, and any
    orphaned or out-of-order `ToolMessage` appearing later is dropped.
    """
    if not messages:
        return []

    patched: list[AnyMessage] = []
    idx = 0
    total = len(messages)

    while idx < total:
        msg = messages[idx]
        if isinstance(msg, ToolMessage):
            # Drop orphaned/out-of-order ToolMessages not immediately following an AIMessage
            idx += 1
            continue

        patched.append(msg)
        idx += 1

        if isinstance(msg, AIMessage):
            tool_calls = getattr(msg, "tool_calls", None) or []
            if not tool_calls:
                continue

            expected_ids: list[str] = []
            expected_set: set[str] = set()
            for tc in tool_calls:
                tc_id = str(tc.get("id") or "")
                if tc_id and tc_id not in expected_set:
                    expected_ids.append(tc_id)
                    expected_set.add(tc_id)

            # Consume only the immediately contiguous ToolMessage block
            adjacent_by_id: dict[str, ToolMessage] = {}
            while idx < total and isinstance(messages[idx], ToolMessage):
                tmsg = messages[idx]
                tid = str(getattr(tmsg, "tool_call_id", None) or "")
                if tid in expected_set and tid not in adjacent_by_id:
                    adjacent_by_id[tid] = tmsg  # type: ignore[assignment]
                idx += 1

            for tc_id in expected_ids:
                if tc_id in adjacent_by_id:
                    patched.append(adjacent_by_id[tc_id])
                else:
                    patched.append(
                        ToolMessage(
                            content="Tool execution was interrupted before completion.",
                            tool_call_id=tc_id,
                        )
                    )

    return patched


async def build_worker_initial_input(
    task: SubTask,
    *,
    max_steps: int,
) -> dict[str, Any]:
    """Construct the initial `WorkerState` input dictionary for `WorkerGraph`."""
    base_files = merge_files(task.get("base_files"), None)
    session = OverlaySession(base_files, task_id=task["task_id"], emit_events=False)

    human_parts = [f"## Delegated Task\n{task['description'].strip()}"]
    context_files = task.get("context_files") or []
    if context_files:
        preload_blocks: list[str] = ["\n## Preloaded Context Files"]
        for file_path in context_files:
            try:
                content = await session.read_file(file_path)
                preload_blocks.append(
                    f'<context_file path="{file_path}">\n{content}\n</context_file>'
                )
            except Exception as exc:
                preload_blocks.append(
                    f'<context_file path="{file_path}" error="{type(exc).__name__}: {exc}" />'
                )
        human_parts.append("\n\n".join(preload_blocks))

    return {
        "messages": [HumanMessage(content="\n".join(human_parts))],
        "subagent_type": task["subagent_type"],
        "task_id": task["task_id"],
        "output_path": task.get("output_path", ""),
        "base_files": base_files,
        "delta": {},
        "steps": 0,
        "max_steps": max_steps,
        "last_action": "starting",
        "final_summary": "",
        "structured": None,
    }


async def build_compiled_subagent_input(
    spec: CompiledSubAgentSpec,
    task: SubTask,
) -> dict[str, Any]:
    """Build isolated input state for a `CompiledSubAgentSpec` graph."""
    isolated_base = merge_files(task.get("base_files"), None)
    if spec.input_mapper is not None:
        isolated_task: SubTask = {
            **task,
            "context_files": list(task.get("context_files") or []),
            "base_files": isolated_base,
        }
        return dict(spec.input_mapper(isolated_task))

    session = OverlaySession(isolated_base, task_id=task["task_id"], emit_events=False)

    parts = [task["description"].strip()]
    if task.get("output_path"):
        parts.append(f"\nTarget output path: {task['output_path']}")

    context_files = task.get("context_files") or []
    if context_files:
        blocks: list[str] = ["\n## Preloaded Context Files"]
        for file_path in context_files:
            try:
                content = await session.read_file(file_path)
                blocks.append(f'<context_file path="{file_path}">\n{content}\n</context_file>')
            except Exception as exc:
                blocks.append(
                    f'<context_file path="{file_path}" error="{type(exc).__name__}: {exc}" />'
                )
        parts.append("\n\n".join(blocks))

    return {"messages": [HumanMessage(content="\n".join(parts))]}


def _sanitize_compiled_delta(
    raw_delta: dict[str, Any],
    *,
    spec_name: str,
    task_id: str | None = None,
    confine_writes: bool = False,
    allowed_output_path: str | None = None,
) -> dict[str, VFSRecord]:
    """Enforce worker `OverlaySession` VFS restrictions on a compiled sub-agent's delta.

    Blocks `/todo.md` modifications, `Tombstone` deletions, path collisions,
    and unsafe traversal paths (and optionally confines writes to `/work/<task_id>`).
    """
    default_dir = f"/work/{task_id}" if task_id else "/"
    norm_allowed = (
        normalize_vfs_path(allowed_output_path, default_dir=default_dir)
        if allowed_output_path and allowed_output_path.strip()
        else None
    )
    sanitized: dict[str, VFSRecord] = {}
    for raw_path, record in raw_delta.items():
        try:
            norm_path = normalize_vfs_path(str(raw_path), default_dir=default_dir)
            if confine_writes and task_id and norm_path != norm_allowed:
                resolve_scoped_state_path(norm_path, scope_root=default_dir)
        except PathTraversalError as exc:
            logger.warning(
                "Stripped unsafe VFS path %r from compiled sub-agent %r delta: %s",
                raw_path,
                spec_name,
                exc,
            )
            continue

        if norm_path == "/todo.md":
            logger.warning(
                "Blocked forbidden /todo.md write in compiled sub-agent %r delta.",
                spec_name,
            )
            continue

        if is_tombstone(record):
            logger.warning(
                "Blocked forbidden deletion tombstone for %r in compiled sub-agent %r delta.",
                norm_path,
                spec_name,
            )
            continue

        if is_live_file(record):
            try:
                assert_no_path_collision(norm_path, sanitized.keys())
            except PathTraversalError as exc:
                logger.warning(
                    "Stripped colliding VFS path %r from compiled sub-agent %r delta: %s",
                    norm_path,
                    spec_name,
                    exc,
                )
                continue
            sanitized[norm_path] = dict(record)  # type: ignore[assignment]
    return sanitized


def extract_compiled_subagent_output(
    spec: CompiledSubAgentSpec,
    final_state: Any,
    *,
    task_id: str | None = None,
    confine_writes: bool = False,
    allowed_output_path: str | None = None,
) -> tuple[str, dict[str, Any] | None, dict[str, VFSRecord]]:
    """Extract `(summary, structured, delta)` from a compiled sub-agent's output state."""
    state_dict: dict[str, Any] = final_state if isinstance(final_state, dict) else {}

    delta: dict[str, VFSRecord] = {}
    if isinstance(state_dict.get("delta"), dict):
        delta = _sanitize_compiled_delta(
            state_dict["delta"],
            spec_name=spec.name,
            task_id=task_id,
            confine_writes=confine_writes,
            allowed_output_path=allowed_output_path,
        )

    structured: dict[str, Any] | None = None
    raw_structured = state_dict.get("structured")
    if isinstance(raw_structured, BaseModel):
        structured = raw_structured.model_dump()
    elif isinstance(raw_structured, dict):
        structured = dict(raw_structured)

    summary = ""
    if spec.output_mapper is not None:
        summary = str(spec.output_mapper(state_dict)).strip()
    elif isinstance(state_dict.get("final_summary"), str) and state_dict["final_summary"].strip():
        summary = state_dict["final_summary"].strip()
    elif isinstance(state_dict.get("final_answer"), str) and state_dict["final_answer"].strip():
        summary = state_dict["final_answer"].strip()
    elif isinstance(state_dict.get("messages"), list) and state_dict["messages"]:
        summary = _extract_message_text(state_dict["messages"][-1])
    elif not isinstance(final_state, dict):
        summary = _extract_message_text(final_state)

    if not summary:
        summary = f"Completed compiled sub-agent {spec.name!r}."

    return summary, structured, delta


def build_worker_graph(
    *,
    settings: Settings | None = None,
    subagent_registry: SubAgentRegistry | None = None,
    model_resolver: ModelResolver | BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    memory_manager: Any = None,
    mcp_manager: Any = None,
    run_ctx: RunContext | None = None,
    emit_events: bool = True,
) -> CompiledStateGraph:
    """Build and compile the stateful `model <-> tools -> finalize` worker graph.

    Used by both:
    - Sync `task` calls (executed concurrently via `asyncio.gather`).
    - Async background tasks (executed on their own checkpointed `thread_id` so they
      support progress tracking, `update_async_task`, and `cancel_async_task`).
    """
    cfg = settings or Settings()
    reg = subagent_registry or get_subagent_registry()
    saver = checkpointer if checkpointer is not None else MemorySaver()
    mem_builder = MemoryContextBuilder(memory_manager) if memory_manager is not None else None

    def _resolve_run_ctx(config: RunnableConfig | None, fallback_thread_id: str) -> RunContext:
        if config is not None and isinstance(config, dict) and "configurable" in config:
            try:
                return extract_run_context(config)
            except Exception:
                pass
        if run_ctx is not None:
            return run_ctx
        return RunContext(
            thread_id=fallback_thread_id,
            user_id="default_user",
        )

    def _resolve_model(spec: SubAgentSpec) -> BaseChatModel:
        model_id = spec.model or cfg.worker_model
        if isinstance(model_resolver, BaseChatModel):
            return model_resolver
        if callable(model_resolver):
            return model_resolver(model_id)
        return _default_model_resolver(model_id, cfg)

    def _require_declarative_spec(name: str) -> SubAgentSpec:
        spec = reg.require(name)
        if not isinstance(spec, SubAgentSpec):
            raise TypeError(
                f"WorkerGraph only runs declarative SubAgentSpec; {name!r} is a CompiledSubAgentSpec."
            )
        return spec

    async def _model_node(
        state: WorkerState,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> dict[str, Any]:
        spec = _require_declarative_spec(state["subagent_type"])
        model = _resolve_model(spec)
        sys_msg = _build_worker_system_message(
            spec,
            state["task_id"],
            state.get("output_path", ""),
        )
        history = patch_dangling_tool_calls(list(state.get("messages") or []))
        # Worker context safeguard: trim older bulky tool outputs to prevent context overflow
        total_chars = sum(len(str(getattr(m, "content", ""))) for m in history)
        char_budget = max(16000, cfg.summary_trigger_tokens * 4)
        if total_chars > char_budget and len(history) > 3:
            trimmed_hist: list[AnyMessage] = []
            cutoff = len(history) - 2
            for idx, m in enumerate(history):
                if idx < cutoff and isinstance(m, ToolMessage) and isinstance(m.content, str) and len(m.content) > 1600:
                    trimmed_hist.append(
                        ToolMessage(
                            content=f"{m.content[:800]}\n... [trimmed earlier worker tool output] ...\n{m.content[-300:]}",
                            tool_call_id=m.tool_call_id,
                            name=getattr(m, "name", None),
                            status=getattr(m, "status", "success"),
                        )
                    )
                else:
                    trimmed_hist.append(m)
            history = trimmed_hist

        latest_query = ""
        for msg in reversed(history):
            if isinstance(msg, HumanMessage):
                latest_query = _extract_message_text(msg)
                if latest_query:
                    break

        if mem_builder is not None:
            active_ctx = _resolve_run_ctx(config, state["task_id"])
            mem_block = await mem_builder.build_prompt_block(
                active_ctx,
                query=latest_query,
                agent_name=spec.name,
            )
            if mem_block:
                sys_msg = SystemMessage(
                    content=inject_memory_into_system_prompt(str(sys_msg.content), mem_block)
                )

        steps = int(state.get("steps") or 0)
        max_steps = int(state.get("max_steps") or spec.max_steps or cfg.worker_recursion_limit)

        if steps >= max_steps:
            wrap_msg = HumanMessage(
                content="Step limit reached. Provide your final concise summary now without calling further tools."
            )
            response = await model.ainvoke([sys_msg, *history, wrap_msg])
            if not isinstance(response, AIMessage):
                response = AIMessage(content=_extract_message_text(response))
            return {
                "messages": [response],
                "last_action": "step limit reached; finalizing",
            }

        tool_schemas = reg.tool_registry.get_tools_for_agent(
            spec.name,
            native_tools=spec.tools,
            mcp_manager=mcp_manager,
            query=latest_query or None,
            spec_policy=spec.mcp_policy,
            spec_servers=spec.mcp_servers,
            for_worker=True,
        )
        bound_model = model.bind_tools(tool_schemas) if tool_schemas else model
        response = await bound_model.ainvoke([sys_msg, *history])
        if not isinstance(response, AIMessage):
            response = AIMessage(content=_extract_message_text(response))

        tool_calls = getattr(response, "tool_calls", None) or []
        if tool_calls:
            names = [str(tc.get("name", "")) for tc in tool_calls]
            last_action = f"requesting tools: {', '.join(names)}"
        else:
            last_action = "completed reasoning"

        return {
            "messages": [response],
            "last_action": last_action,
        }

    def _route_after_model(state: WorkerState) -> str:
        messages = state.get("messages") or []
        if not messages:
            return "finalize"
        last_msg = messages[-1]
        steps = int(state.get("steps") or 0)
        max_steps = int(state.get("max_steps") or cfg.worker_recursion_limit)
        if (
            isinstance(last_msg, AIMessage)
            and (getattr(last_msg, "tool_calls", None) or [])
            and steps < max_steps
        ):
            return "tools"
        return "finalize"

    async def _tools_node(
        state: WorkerState,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> dict[str, Any]:
        spec = _require_declarative_spec(state["subagent_type"])
        messages = state.get("messages") or []
        last_msg = messages[-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []

        # Combine immutable base_files with delta produced in earlier steps of this worker
        effective_base = merge_files(state.get("base_files"), state.get("delta"))
        session = OverlaySession(
            effective_base,
            task_id=state["task_id"],
            emit_events=emit_events,
            confine_writes=cfg.worker_confine_to_work_dir,
            allowed_output_path=state.get("output_path") or None,
        )
        active_ctx = _resolve_run_ctx(config, state["task_id"])

        steps = int(state.get("steps") or 0) + 1
        tool_messages: list[ToolMessage] = []
        called_names: list[str] = []

        allowed_for_worker: set[str] = set(spec.tools)
        if mcp_manager is not None:
            allowed_for_worker.update(
                mcp_manager.select_mcp_tool_names_for_agent(
                    spec.name,
                    limit=None,
                    spec_policy=spec.mcp_policy,
                    spec_servers=spec.mcp_servers,
                )
            )

        for idx, tc in enumerate(tool_calls):
            tc_name = str(tc.get("name", ""))
            tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
            tc_id = str(tc.get("id") or f"{state['task_id']}_tc_{steps}_{idx}")
            called_names.append(tc_name)
            worker_tool_ctx = ToolContext(
                run_ctx=active_ctx,
                settings=cfg,
                subagent_registry=reg,
                memory_manager=memory_manager,
                mcp_manager=mcp_manager,
                tool_call_id=tc_id,
                agent_name=spec.name,
            )
            try:
                outcome = await reg.tool_registry.execute_outcome(
                    tc_name,
                    tc_args,
                    session,
                    ctx=worker_tool_ctx,
                    allowed_tools=allowed_for_worker,
                    for_worker=True,
                )
                tool_messages.append(outcome.to_tool_message(tool_call_id=tc_id, name=tc_name))
            except GraphInterrupt:
                raise
            except Exception as exc:
                tool_output = f"Error executing {tc_name}: {type(exc).__name__}: {exc}"
                tool_messages.append(
                    ToolMessage(content=tool_output, tool_call_id=tc_id, name=tc_name, status="error")
                )

        step_delta = session.delta
        last_action = f"step {steps}: ran {', '.join(called_names)}"
        if emit_events:
            emit_custom_event(
                "subagent_progress",
                {
                    "task_id": state["task_id"],
                    "subagent_type": spec.name,
                    "steps": steps,
                    "last_action": last_action,
                    "files_changed": sorted(
                        merge_files(state.get("delta"), step_delta).keys()
                    ),
                },
            )

        return {
            "messages": tool_messages,
            "delta": step_delta,
            "steps": steps,
            "last_action": last_action,
        }

    async def _finalize_node(state: WorkerState) -> dict[str, Any]:
        spec = _require_declarative_spec(state["subagent_type"])
        messages = list(state.get("messages") or [])
        last_text = _extract_message_text(messages[-1]) if messages else ""

        structured_data: dict[str, Any] | None = None
        if spec.response_format is not None:
            structured_data = _parse_structured_output(last_text, spec.response_format)
            if structured_data is None:
                model = _resolve_model(spec)
                if hasattr(model, "with_structured_output"):
                    try:
                        sys_msg = _build_worker_system_message(
                            spec,
                            state["task_id"],
                            state.get("output_path", ""),
                        )
                        history = patch_dangling_tool_calls(messages)
                        extractor = model.with_structured_output(spec.response_format)
                        extracted = await extractor.ainvoke([sys_msg, *history])
                        if isinstance(extracted, BaseModel):
                            structured_data = extracted.model_dump()
                        elif isinstance(extracted, dict):
                            structured_data = dict(extracted)
                    except Exception:
                        structured_data = None
            if structured_data is not None and not last_text:
                last_text = json.dumps(structured_data)

        if not last_text:
            changed = sorted((state.get("delta") or {}).keys())
            last_text = (
                f"Completed task {state['task_id']} ({len(changed)} file(s) modified: {changed})."
                if changed
                else f"Completed task {state['task_id']}."
            )

        return {
            "final_summary": last_text,
            "structured": structured_data,
            "last_action": "completed",
        }

    graph = StateGraph(WorkerState)
    graph.add_node("model", _model_node)
    graph.add_node("tools", _tools_node)
    graph.add_node("finalize", _finalize_node)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", _route_after_model, ["tools", "finalize"])
    graph.add_edge("tools", "model")
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=saver)


async def run_worker_subtask(
    task: SubTask,
    *,
    settings: Settings | None = None,
    subagent_registry: SubAgentRegistry | None = None,
    model_resolver: ModelResolver | BaseChatModel | None = None,
    worker_graph: CompiledStateGraph | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    memory_manager: Any = None,
    mcp_manager: Any = None,
    run_ctx: RunContext | None = None,
) -> WorkerResult:
    """Execute a single `SubTask` synchronously via the compiled `WorkerGraph`.

    Never raises unhandled exceptions so parallel `asyncio.gather` batches remain safe.
    """
    cfg = settings or Settings()
    reg = subagent_registry or get_subagent_registry()
    task_id = task["task_id"]
    tool_call_id = task["tool_call_id"]
    subagent_type = task["subagent_type"]

    tokens = bind_event_context(
        task_id=task_id,
        role=subagent_type,
        ns=("subagent", subagent_type, task_id),
    )
    start_ts = time.perf_counter()

    try:
        spec = reg.get(subagent_type)
        if spec is None:
            available = ", ".join(reg.names())
            err = f"Unknown subagent_type {subagent_type!r}. Available sub-agents: {available}."
            emit_custom_event(
                "subagent_rejected",
                {"task_id": task_id, "subagent_type": subagent_type, "error": err},
            )
            return WorkerResult(
                task_id=task_id,
                tool_call_id=tool_call_id,
                subagent_type=subagent_type,
                status="rejected",
                summary=err,
                structured=None,
                files_changed=[],
                delta={},
                error=err,
                duration_s=round(time.perf_counter() - start_ts, 4),
            )

        emit_custom_event(
            "subagent_started",
            {
                "task_id": task_id,
                "subagent_type": subagent_type,
                "description": task["description"],
                "context_files": list(task.get("context_files") or []),
                "output_path": task.get("output_path", ""),
            },
        )

        # Isolate each synchronous run on a unique checkpoint thread_id so reusing a
        # `task_id` on a shared checkpointer can never leak or conflict with prior state.
        checkpoint_thread_id = f"{task_id}__run_{uuid.uuid4().hex[:8]}"

        if isinstance(spec, CompiledSubAgentSpec):
            compiled_input = await build_compiled_subagent_input(spec, task)
            cfg_meta: dict[str, Any] = {"thread_id": checkpoint_thread_id}
            if run_ctx is not None:
                cfg_meta["user_id"] = run_ctx.user_id
            run_cfg = {
                "configurable": cfg_meta,
                "recursion_limit": max(25, cfg.worker_recursion_limit * 3 + 5),
            }
            if hasattr(spec.runnable, "ainvoke"):
                final_state = await asyncio.wait_for(
                    spec.runnable.ainvoke(compiled_input, config=run_cfg),
                    timeout=cfg.worker_timeout_s,
                )
            else:
                final_state = await _run_sync_runnable_with_timeout(
                    spec.runnable,
                    compiled_input,
                    run_cfg,
                    timeout_s=cfg.worker_timeout_s,
                )
            summary, structured, delta = extract_compiled_subagent_output(
                spec,
                final_state,
                task_id=task_id,
                confine_writes=cfg.worker_confine_to_work_dir,
                allowed_output_path=task.get("output_path") or None,
            )
            raw_interrupts = final_state.get("__interrupt__") if isinstance(final_state, dict) else None
            compiled_failed = isinstance(final_state, dict) and final_state.get("status") == "error"
            compiled_error = (
                str(final_state.get("execution_error") or summary)
                if compiled_failed
                else None
            )
        else:
            graph = worker_graph or build_worker_graph(
                settings=cfg,
                subagent_registry=reg,
                model_resolver=model_resolver,
                checkpointer=checkpointer,
                memory_manager=memory_manager,
                mcp_manager=mcp_manager,
                run_ctx=run_ctx,
            )
            max_steps = spec.max_steps or cfg.worker_recursion_limit
            initial_input = await build_worker_initial_input(task, max_steps=max_steps)
            cfg_meta = {"thread_id": checkpoint_thread_id}
            if run_ctx is not None:
                cfg_meta["user_id"] = run_ctx.user_id
            run_cfg = {
                "configurable": cfg_meta,
                "recursion_limit": max(25, max_steps * 3 + 5),
            }

            final_state = await asyncio.wait_for(
                graph.ainvoke(initial_input, config=run_cfg),
                timeout=cfg.worker_timeout_s,
            )

            delta = merge_files(final_state.get("delta"), None)
            summary = str(final_state.get("final_summary") or "")
            structured = final_state.get("structured")
            raw_interrupts = final_state.get("__interrupt__") if isinstance(final_state, dict) else None
            compiled_failed = False
            compiled_error = None

        files_changed = sorted(delta.keys())
        duration_s = round(time.perf_counter() - start_ts, 4)

        if raw_interrupts:
            interrupt_payloads = [
                getattr(it, "value", it) for it in raw_interrupts
            ]
            wait_summary = (
                f"Sub-agent {subagent_type!r} ({task_id}) paused awaiting human input/approval: "
                f"{json.dumps(interrupt_payloads, default=str)}"
            )
            emit_custom_event(
                "subagent_interrupted",
                {
                    "task_id": task_id,
                    "subagent_type": subagent_type,
                    "interrupts": interrupt_payloads,
                    "duration_s": duration_s,
                },
            )
            return WorkerResult(
                task_id=task_id,
                tool_call_id=tool_call_id,
                subagent_type=subagent_type,
                status="waiting",
                summary=wait_summary,
                structured={"interrupts": interrupt_payloads},
                files_changed=files_changed,
                delta=delta,
                error=None,
                duration_s=duration_s,
            )

        if compiled_failed:
            emit_custom_event(
                "subagent_failed",
                {
                    "task_id": task_id,
                    "subagent_type": subagent_type,
                    "status": "failed",
                    "error": compiled_error,
                    "duration_s": duration_s,
                },
            )
            return WorkerResult(
                task_id=task_id,
                tool_call_id=tool_call_id,
                subagent_type=subagent_type,
                status="failed",
                summary=summary,
                structured=structured,
                files_changed=files_changed,
                delta=delta,
                error=compiled_error,
                duration_s=duration_s,
            )

        emit_custom_event(
            "subagent_completed",
            {
                "task_id": task_id,
                "subagent_type": subagent_type,
                "files_changed": files_changed,
                "duration_s": duration_s,
            },
        )

        return WorkerResult(
            task_id=task_id,
            tool_call_id=tool_call_id,
            subagent_type=subagent_type,
            status="success",
            summary=summary,
            structured=structured,
            files_changed=files_changed,
            delta=delta,
            error=None,
            duration_s=duration_s,
        )

    except (asyncio.TimeoutError, TimeoutError):
        duration_s = round(time.perf_counter() - start_ts, 4)
        err = f"Sub-agent {subagent_type!r} ({task_id}) timed out after {cfg.worker_timeout_s}s."
        emit_custom_event(
            "subagent_failed",
            {
                "task_id": task_id,
                "subagent_type": subagent_type,
                "status": "timeout",
                "error": err,
                "duration_s": duration_s,
            },
        )
        return WorkerResult(
            task_id=task_id,
            tool_call_id=tool_call_id,
            subagent_type=subagent_type,
            status="timeout",
            summary=err,
            structured=None,
            files_changed=[],
            delta={},
            error=err,
            duration_s=duration_s,
        )

    except Exception as exc:
        duration_s = round(time.perf_counter() - start_ts, 4)
        err = f"{type(exc).__name__}: {exc}"
        emit_custom_event(
            "subagent_failed",
            {
                "task_id": task_id,
                "subagent_type": subagent_type,
                "status": "failed",
                "error": err,
                "duration_s": duration_s,
            },
        )
        return WorkerResult(
            task_id=task_id,
            tool_call_id=tool_call_id,
            subagent_type=subagent_type,
            status="failed",
            summary=f"Sub-agent {subagent_type!r} ({task_id}) failed: {err}",
            structured=None,
            files_changed=[],
            delta={},
            error=err,
            duration_s=duration_s,
        )

    finally:
        reset_event_context(tokens)
