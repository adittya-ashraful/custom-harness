"""Main LangGraph Orchestrator graph builder for the Custom AI Harness."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from harness.core.config import RunContext, extract_run_context
from harness.core.events import emit_custom_event, parse_todo_counts
from harness.core.settings import BackendMismatchError, Settings
from harness.core.spawner import (
    AsyncTaskManager,
    execute_orchestrator_tool_calls,
    ingest_durable_detached_subtasks,
)
from harness.filesystem.backend import MemoryBackend
from harness.memory.context import MemoryContextBuilder, inject_memory_into_system_prompt
from harness.state import HarnessState, is_live_file, make_file_entry
from harness.subagents.registry import SubAgentRegistry, get_subagent_registry
from harness.subagents.worker import ModelResolver, patch_dangling_tool_calls
from harness.tools.registry import ToolContext, ToolRegistry

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "system.md"
_SUBAGENT_CATALOG_PLACEHOLDER = "{{subagent_catalog}}"


def load_system_prompt(
    prompt_path: Path | str = SYSTEM_PROMPT_PATH,
    *,
    subagent_registry: SubAgentRegistry | None = None,
) -> str:
    """Load the main orchestrator system prompt from `prompts/system.md` and render dynamic sections."""
    path = Path(prompt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Orchestrator system prompt file not found: {path}")
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Orchestrator system prompt file is empty: {path}")

    reg = subagent_registry or get_subagent_registry()
    catalog = reg.format_agent_catalog() or "- (no sub-agents registered)"
    if _SUBAGENT_CATALOG_PLACEHOLDER in raw:
        return raw.replace(_SUBAGENT_CATALOG_PLACEHOLDER, catalog)
    return f"{raw}\n\n## Available Sub-Agents\n{catalog}"


def _default_model_resolver(model_name: str, settings: Settings) -> BaseChatModel:
    """Instantiate a LangChain chat model from `provider:model` notation."""
    kwargs: dict[str, Any] = {}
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
            elif isinstance(block, dict):
                btype = str(block.get("type") or "")
                if btype == "text" and "text" in block:
                    parts.append(str(block["text"]))
                elif btype:
                    parts.append(f"[{btype}]")
        return "\n".join(parts).strip()
    return str(content).strip()


def _extract_latest_human_query(messages: list[AnyMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            # Skip synthetic async sub-agent notification messages when looking for user intent
            extra = getattr(msg, "additional_kwargs", None) or {}
            if isinstance(extra, dict) and "notification" in extra:
                continue
            text = _extract_message_text(msg)
            if text:
                return text
    return ""


def _estimate_text_tokens(text: str) -> int:
    """Estimate tokens accurately for both ASCII and non-ASCII scripts (e.g. Bengali/CJK)."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    # ASCII averages ~4 chars/token; Bengali/Indic/CJK UTF-8 averages ~1-1.5 tokens/char
    return max(1, (ascii_chars // 4) + int(non_ascii_chars * 1.5))


def _estimate_message_tokens(msg: AnyMessage) -> int:
    """Estimate token count for a single message including multimodal blocks and tool calls."""
    tokens = 4  # per-message framing overhead
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        tokens += _estimate_text_tokens(content)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                tokens += _estimate_text_tokens(block)
            elif isinstance(block, dict):
                btype = str(block.get("type") or "")
                if btype == "text":
                    tokens += _estimate_text_tokens(str(block.get("text") or ""))
                elif btype in ("image", "audio", "file"):
                    tokens += 800
                else:
                    tokens += 128
    else:
        tokens += _estimate_text_tokens(str(content))

    tool_calls = getattr(msg, "tool_calls", None) or []
    if tool_calls:
        tokens += _estimate_text_tokens(str(tool_calls))
    return tokens


def _estimate_messages_tokens(
    messages: list[AnyMessage],
    *,
    system_prompt: str = "",
    tool_schemas: list[Any] | None = None,
) -> int:
    """Estimate total context tokens, preferring provider `usage_metadata.input_tokens` when present."""
    # Check latest AIMessage usage_metadata for authoritative provider token counts
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if isinstance(msg, AIMessage):
            usage = getattr(msg, "usage_metadata", None)
            if isinstance(usage, dict) and isinstance(usage.get("input_tokens"), int) and usage["input_tokens"] > 0:
                base_tokens = int(usage["input_tokens"])
                output_tokens = int(usage.get("output_tokens") or 0)
                delta = sum(_estimate_message_tokens(m) for m in messages[idx + 1 :])
                return base_tokens + output_tokens + delta
            break

    total = _estimate_text_tokens(system_prompt) if system_prompt else 0
    if tool_schemas:
        for schema in tool_schemas:
            name = str(getattr(schema, "name", "") or "")
            desc = str(getattr(schema, "description", "") or "")
            total += 24 + _estimate_text_tokens(name) + _estimate_text_tokens(desc)
    total += sum(_estimate_message_tokens(m) for m in messages)
    return max(0, total)


def _find_safe_summary_split(
    messages: list[AnyMessage],
    keep_messages: int,
) -> int:
    """Return an index `split_idx` separating messages to summarize from messages to keep.

    Guarantees:
    - Never splits inside an `AIMessage(tool_calls=...) -> ToolMessage` sequence.
    - Prefers starting the kept tail on a `HumanMessage` boundary so the remaining history
      never begins with an orphaned `AIMessage` or `ToolMessage`.
    """
    n = len(messages)
    if n <= keep_messages:
        return 0
    split_idx = n - keep_messages

    # Walk backwards past ToolMessages so their preceding AIMessage stays kept too
    while split_idx > 0 and isinstance(messages[split_idx], ToolMessage):
        split_idx -= 1

    # Walk backwards if split_idx landed on an AIMessage so kept history starts at a HumanMessage
    while split_idx > 0 and isinstance(messages[split_idx], AIMessage):
        split_idx -= 1

    # Also ensure the last summarized message is not an AIMessage with tool_calls
    if split_idx > 0:
        prev_msg = messages[split_idx - 1]
        if isinstance(prev_msg, AIMessage) and (getattr(prev_msg, "tool_calls", None) or []):
            split_idx -= 1

    return max(0, split_idx)


def _trim_oversized_messages_for_model(
    messages: list[AnyMessage],
    *,
    max_tokens: int,
) -> list[AnyMessage]:
    """Soft-trim older oversized `ToolMessage`s when even short histories exceed budget."""
    if _estimate_messages_tokens(messages) <= max_tokens:
        return messages
    trimmed: list[AnyMessage] = []
    # Keep the latest 2 messages untouched; trim older bulky tool responses
    cutoff = max(0, len(messages) - 2)
    for idx, msg in enumerate(messages):
        if idx < cutoff and isinstance(msg, ToolMessage) and isinstance(msg.content, str) and len(msg.content) > 2000:
            preview = msg.content[:1000]
            tail = msg.content[-400:]
            omitted = len(msg.content) - 1400
            trimmed.append(
                ToolMessage(
                    content=f"{preview}\n... [trimmed {omitted} chars from earlier tool output] ...\n{tail}",
                    tool_call_id=msg.tool_call_id,
                    name=getattr(msg, "name", None),
                    id=getattr(msg, "id", None),
                    status=getattr(msg, "status", "success"),
                )
            )
        else:
            trimmed.append(msg)
    return trimmed


_MAX_SUMMARY_TRANSCRIPT_CHARS = 40000


def _format_messages_for_summary(messages: list[AnyMessage]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = getattr(msg, "type", msg.__class__.__name__)
        text = _extract_message_text(msg)
        tool_calls = getattr(msg, "tool_calls", None) or []
        if tool_calls:
            tc_names = ", ".join(str(tc.get("name", "")) for tc in tool_calls)
            lines.append(f"{role} [called tools: {tc_names}]: {text}".strip())
        elif text:
            lines.append(f"{role}: {text}")
    transcript = "\n".join(lines)
    if len(transcript) > _MAX_SUMMARY_TRANSCRIPT_CHARS:
        half = _MAX_SUMMARY_TRANSCRIPT_CHARS // 2
        transcript = (
            f"{transcript[:half]}\n\n... [middle transcript truncated] ...\n\n"
            f"{transcript[-half:]}"
        )
    return transcript


def _build_dynamic_context_sections(
    state: HarnessState | dict[str, Any],
    *,
    mcp_manager: Any = None,
) -> list[str]:
    """Build optional runtime context blocks (summary, active plan, async tasks, MCP servers)."""
    sections: list[str] = []

    summary = str(state.get("summary") or "").strip()
    if summary:
        sections.append(f"<conversation_summary>\n{summary}\n</conversation_summary>")

    files = state.get("files") or {}
    todo_rec = files.get("/todo.md")
    if is_live_file(todo_rec):
        todo_content = todo_rec["content"].strip()
        if todo_content:
            counts = parse_todo_counts(todo_content)
            header = (
                f"Active /todo.md ({counts['completed']}/{counts['total']} completed, "
                f"{counts['in_progress']} in progress, {counts['pending']} pending):"
            )
            sections.append(f"<active_plan>\n{header}\n\n{todo_content}\n</active_plan>")

    async_tasks = state.get("async_tasks") or {}
    active_bg = [
        rec
        for rec in async_tasks.values()
        if isinstance(rec, dict)
        and (
            rec.get("status") in ("pending", "running", "waiting")
            or not rec.get("delivered", True)
        )
    ]
    if active_bg:
        bg_lines = ["<background_tasks>"]
        for rec in sorted(active_bg, key=lambda r: str(r.get("created_at") or "")):
            bg_lines.append(
                f"- task_id=`{rec.get('task_id')}` | subagent=`{rec.get('subagent_type')}` "
                f"| status=`{rec.get('status')}` | steps={rec.get('steps', 0)} "
                f"| last_action={rec.get('last_action', '')}"
            )
        bg_lines.append("</background_tasks>")
        sections.append("\n".join(bg_lines))

    if mcp_manager is not None:
        try:
            servers = mcp_manager.list_servers()
        except Exception:
            servers = []
        if servers:
            mcp_lines = ["<mcp_servers>"]
            for entry in servers:
                cfg = entry.get("config") or {}
                health = entry.get("health") or {}
                tools = entry.get("tools") or []
                mcp_lines.append(
                    f"- `{cfg.get('name')}` (transport={cfg.get('transport')}, "
                    f"status={health.get('status')}, tools={len(tools)})"
                )
            mcp_lines.append("</mcp_servers>")
            sections.append("\n".join(mcp_lines))

    return sections


def _resolve_run_ctx(config: RunnableConfig | dict[str, Any] | None) -> RunContext:
    if config is not None and isinstance(config, dict) and "configurable" in config:
        return extract_run_context(config)
    return RunContext(thread_id="default_thread", user_id="default_user")


def build_harness_graph(
    *,
    settings: Settings | None = None,
    tool_registry: ToolRegistry | None = None,
    subagent_registry: SubAgentRegistry | None = None,
    model_resolver: ModelResolver | BaseChatModel | None = None,
    summary_model: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    task_manager: AsyncTaskManager | None = None,
    memory_manager: Any = None,
    mcp_manager: Any = None,
    subtask_dispatcher: Any = None,
    system_prompt: str | None = None,
    prompt_path: Path | str = SYSTEM_PROMPT_PATH,
    emit_events: bool = True,
) -> CompiledStateGraph:
    """Build and compile the main LangGraph Orchestrator graph over `HarnessState`.

    Graph topology:
    `START -> init_and_ingest -> maybe_summarize -> orchestrator_model -> (orchestrator_tools -> maybe_summarize | END)`

    Integrates:
    - VFS backend consistency guard (`BackendMismatchError`) and in-memory VFS sessions.
    - Automatic ingestion of completed async background sub-agent results (`AsyncTaskManager`).
    - Safe turn-boundary rolling conversation summarization (`summary_trigger_tokens`).
    - Persistent long-term memory injection (`MemoryContextBuilder`: `user` and `agent` scopes).
    - Unified native Harness tools + query-selected MCP 2.0 tools + parallel sync `task`.
    - Native LangGraph `interrupt()` pass-through for MCP HITL approval & MCP 2.0 elicitation.
    """
    cfg = settings or Settings()
    t_reg = tool_registry or ToolRegistry(include_delegation=False)
    sub_reg = subagent_registry or SubAgentRegistry(tool_registry=t_reg)

    # Ensure orchestrator delegation & MCP inspection tools are bound against `sub_reg`
    if t_reg.get("task") is None:
        t_reg.register_delegation_tools(sub_reg)
    if t_reg.get("list_mcp_servers") is None:
        t_reg.register_mcp_management_tools()

    saver = checkpointer if checkpointer is not None else MemorySaver()
    mem_builder = MemoryContextBuilder(memory_manager) if memory_manager is not None else None
    vfs_backend = MemoryBackend()

    def _get_chat_model(model_id: str) -> BaseChatModel:
        if isinstance(model_resolver, BaseChatModel):
            return model_resolver
        if callable(model_resolver):
            return model_resolver(model_id)
        return _default_model_resolver(model_id, cfg)

    def _get_summary_model() -> BaseChatModel:
        if summary_model is not None:
            return summary_model
        return _get_chat_model(cfg.summary_model)

    def _resolve_base_system_prompt() -> str:
        if system_prompt is not None and system_prompt.strip():
            catalog = sub_reg.format_agent_catalog() or "- (no sub-agents registered)"
            if _SUBAGENT_CATALOG_PLACEHOLDER in system_prompt:
                return system_prompt.replace(_SUBAGENT_CATALOG_PLACEHOLDER, catalog)
            return system_prompt.strip()
        return load_system_prompt(prompt_path, subagent_registry=sub_reg)

    async def _init_and_ingest_node(
        state: HarnessState,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> dict[str, Any]:
        existing_backend = state.get("vfs_backend")
        if existing_backend is not None and existing_backend != cfg.vfs_backend:
            raise BackendMismatchError(
                f"Cannot resume thread created with vfs_backend={existing_backend!r} "
                f"under configured vfs_backend={cfg.vfs_backend!r}."
            )

        update: dict[str, Any] = {}
        if existing_backend is None:
            update["vfs_backend"] = cfg.vfs_backend

        if task_manager is not None:
            run_ctx = _resolve_run_ctx(config)
            ingested = await task_manager.ingest_completed(
                run_ctx.thread_id,
                current_files=state.get("files"),
            )
            if ingested:
                update.update(ingested)

        if subtask_dispatcher is not None:
            run_ctx = _resolve_run_ctx(config)
            cur_files = update.get("files") or state.get("files")
            dur_ingested = await ingest_durable_detached_subtasks(
                subtask_dispatcher._subtask_store,
                run_ctx.thread_id,
                current_files=cur_files,
            )
            if dur_ingested:
                if "messages" in update and "messages" in dur_ingested:
                    update["messages"] = [*update["messages"], *dur_ingested["messages"]]
                elif "messages" in dur_ingested:
                    update["messages"] = dur_ingested["messages"]
                if "async_tasks" in dur_ingested:
                    update["async_tasks"] = {
                        **(update.get("async_tasks") or {}),
                        **dur_ingested["async_tasks"],
                    }
                if "files" in dur_ingested:
                    from harness.state import merge_files

                    update["files"] = merge_files(update.get("files"), dur_ingested["files"])

        return update

    async def _maybe_summarize_node(
        state: HarnessState,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> dict[str, Any]:
        del config
        messages = list(state.get("messages") or [])
        if len(messages) <= cfg.summary_keep_messages:
            return {}

        # Avoid per-step mid-tool-loop thrashing: only trigger summarization at turn boundaries
        # (when the latest message is a HumanMessage) OR when tokens exceed 1.5x trigger threshold.
        est_tokens = _estimate_messages_tokens(messages)
        if est_tokens < cfg.summary_trigger_tokens:
            return {}
        if not isinstance(messages[-1], HumanMessage) and est_tokens < int(cfg.summary_trigger_tokens * 1.5):
            return {}

        split_idx = _find_safe_summary_split(messages, cfg.summary_keep_messages)
        if split_idx <= 0:
            return {}

        to_summarize = messages[:split_idx]
        removable_ids = [m.id for m in to_summarize if getattr(m, "id", None)]
        if not removable_ids:
            return {}

        existing_summary = str(state.get("summary") or "").strip()
        transcript = _format_messages_for_summary(to_summarize)
        if not transcript:
            return {}

        prompt_parts = [
            "Condense the earlier conversation history into a concise, accurate, factual summary.",
            "Preserve key user goals, decisions, constraints, file paths created/edited, "
            "important tool/SQL/MCP results, and open follow-ups. Omit filler.",
        ]
        if existing_summary:
            prompt_parts.append(f"\nExisting summary:\n{existing_summary}")
        prompt_parts.append(f"\nNew earlier messages to fold into the summary:\n{transcript}")

        try:
            sum_llm = _get_summary_model()
            resp = await sum_llm.ainvoke(
                [
                    SystemMessage(
                        content="You maintain concise, accurate rolling conversation summaries."
                    ),
                    HumanMessage(content="\n".join(prompt_parts)),
                ]
            )
            new_summary = _extract_message_text(resp)
        except Exception as exc:
            logger.warning("Rolling summarization failed (%s); keeping full history.", exc)
            return {}

        if not new_summary:
            return {}

        # Archive compacted transcript into VFS `/history/summary_<n>.md` so exact details stay searchable via grep/read_file
        existing_files = state.get("files") or {}
        existing_archives = [
            p for p in existing_files.keys() if p.startswith("/history/summary_") and p.endswith(".md")
        ]
        archive_idx = len(existing_archives) + 1
        archive_path = f"/history/summary_{archive_idx}.md"
        archive_content = (
            f"# Archived Conversation Segment {archive_idx}\n\n"
            f"## Summary\n{new_summary}\n\n"
            f"## Compacted Transcript\n{transcript}\n"
        )

        if emit_events:
            emit_custom_event(
                "orchestrator_context_summarized",
                {
                    "estimated_tokens_before": est_tokens,
                    "messages_removed": len(removable_ids),
                    "summary_chars": len(new_summary),
                    "archive_path": archive_path,
                },
            )

        return {
            "summary": new_summary,
            "files": {archive_path: make_file_entry(archive_content, writer="orchestrator")},
            "messages": [RemoveMessage(id=mid) for mid in removable_ids],
        }

    def _count_turn_tool_cycles(messages: list[AnyMessage]) -> int:
        cycles = 0
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                extra = getattr(msg, "additional_kwargs", None) or {}
                if isinstance(extra, dict) and "notification" in extra:
                    continue
                break
            if isinstance(msg, AIMessage) and (getattr(msg, "tool_calls", None) or []):
                cycles += 1
        return cycles

    async def _orchestrator_model_node(
        state: HarnessState,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> dict[str, Any]:
        run_ctx = _resolve_run_ctx(config)
        history = patch_dangling_tool_calls(list(state.get("messages") or []))
        latest_query = _extract_latest_human_query(history)

        # Prompt-caching friendly separation: keep static base prompt byte-identical in messages[0]
        # and place per-turn dynamic sections in a separate dynamic SystemMessage.
        static_prompt = _resolve_base_system_prompt()
        dynamic_sections = _build_dynamic_context_sections(state, mcp_manager=mcp_manager)

        if mem_builder is not None:
            mem_block = await mem_builder.build_prompt_block(
                run_ctx,
                query=latest_query,
                agent_name="orchestrator",
            )
            if mem_block:
                dynamic_sections.append(mem_block)

        system_messages: list[SystemMessage] = [SystemMessage(content=static_prompt)]
        if dynamic_sections:
            system_messages.append(SystemMessage(content="\n\n".join(dynamic_sections)))

        tool_schemas = t_reg.get_tools_for_agent(
            "orchestrator",
            mcp_manager=mcp_manager,
            query=latest_query or None,
            for_worker=False,
        )

        # Soft-trim oversized earlier tool outputs if context still exceeds 2x summary trigger
        history = _trim_oversized_messages_for_model(
            history,
            max_tokens=max(4000, cfg.summary_trigger_tokens * 2),
        )

        # Graceful wrap-up before hitting LangGraph recursion limit
        turn_cycles = _count_turn_tool_cycles(history)
        wrap_up_limit = max(2, cfg.orchestrator_recursion_limit - 1)
        is_wrap_up = turn_cycles >= wrap_up_limit

        if emit_events:
            emit_custom_event(
                "orchestrator_model_started",
                {
                    "thread_id": run_ctx.thread_id,
                    "user_id": run_ctx.user_id,
                    "tool_count": 0 if is_wrap_up else len(tool_schemas),
                    "message_count": len(history),
                    "wrap_up": is_wrap_up,
                },
            )

        model = _get_chat_model(cfg.orchestrator_model)
        if is_wrap_up:
            wrap_msg = HumanMessage(
                content=(
                    "You have reached the step limit for this turn. "
                    "Do not call any more tools; provide your clear, final response now "
                    "summarizing everything completed and any remaining items."
                )
            )
            response = await model.ainvoke([*system_messages, *history, wrap_msg])
        else:
            bound_model = model.bind_tools(tool_schemas) if tool_schemas else model
            response = await bound_model.ainvoke([*system_messages, *history])
        if not isinstance(response, AIMessage):
            response = AIMessage(content=_extract_message_text(response))

        tool_calls = getattr(response, "tool_calls", None) or []
        if emit_events:
            emit_custom_event(
                "orchestrator_model_completed",
                {
                    "thread_id": run_ctx.thread_id,
                    "tool_call_names": [str(tc.get("name", "")) for tc in tool_calls],
                    "has_tool_calls": bool(tool_calls),
                },
            )

        # On clean finish (no tool calls): check unfinished /todo.md & optional auto-memory extraction
        if not tool_calls:
            todo_rec = (state.get("files") or {}).get("/todo.md")
            if is_live_file(todo_rec) and emit_events:
                counts = parse_todo_counts(todo_rec["content"])
                if counts["pending"] > 0 or counts["in_progress"] > 0:
                    emit_custom_event(
                        "todo_incomplete_warning",
                        {
                            "thread_id": run_ctx.thread_id,
                            "remaining_pending": counts["pending"],
                            "remaining_in_progress": counts["in_progress"],
                            "completed": counts["completed"],
                            "total": counts["total"],
                        },
                    )
            if (
                cfg.auto_extract_memories
                and memory_manager is not None
                and latest_query
                and hasattr(memory_manager, "auto_extract_from_turn")
            ):
                try:
                    await memory_manager.auto_extract_from_turn(
                        run_ctx,
                        user_message=latest_query,
                        assistant_message=_extract_message_text(response),
                    )
                except Exception as exc:
                    logger.debug("Auto memory extraction skipped (%s).", exc)

        return {"messages": [response]}

    def _route_after_model(state: HarnessState) -> str:
        messages = state.get("messages") or []
        if not messages:
            return END
        last_msg = messages[-1]
        if isinstance(last_msg, AIMessage) and (getattr(last_msg, "tool_calls", None) or []):
            return "orchestrator_tools"
        return END

    async def _orchestrator_tools_node(
        state: HarnessState,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> dict[str, Any]:
        run_ctx = _resolve_run_ctx(config)
        messages = state.get("messages") or []
        if not messages:
            return {}
        last_msg = messages[-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        if not tool_calls:
            return {}

        parent_run_id: str | None = None
        if isinstance(config, dict) and isinstance(config.get("configurable"), dict):
            raw_rid = config["configurable"].get("langgraph_run_id")
            if raw_rid:
                parent_run_id = str(raw_rid)

        session = await vfs_backend.open_session(run_ctx, state.get("files"))
        ctx = ToolContext(
            run_ctx=run_ctx,
            state_files=dict(state.get("files") or {}),
            async_tasks=dict(state.get("async_tasks") or {}),
            approved_calls=list(state.get("approved_calls") or []),
            settings=cfg,
            subagent_registry=sub_reg,
            task_manager=task_manager,
            memory_manager=memory_manager,
            mcp_manager=mcp_manager,
            subtask_dispatcher=subtask_dispatcher,
            parent_run_id=parent_run_id,
            model_resolver=_get_chat_model,
            agent_name="orchestrator",
        )

        try:
            tool_messages, state_update = await execute_orchestrator_tool_calls(
                list(tool_calls),
                session,
                registry=t_reg,
                ctx=ctx,
                checkpointer=saver,
            )
        except GraphInterrupt:
            # Propagate HITL approval and MCP 2.0 elicitation interrupts cleanly to LangGraph
            raise

        result_update: dict[str, Any] = dict(state_update)
        result_update["messages"] = tool_messages
        return result_update

    graph = StateGraph(HarnessState)
    graph.add_node("init_and_ingest", _init_and_ingest_node)
    graph.add_node("maybe_summarize", _maybe_summarize_node)
    graph.add_node("orchestrator_model", _orchestrator_model_node)
    graph.add_node("orchestrator_tools", _orchestrator_tools_node)

    graph.add_edge(START, "init_and_ingest")
    graph.add_edge("init_and_ingest", "maybe_summarize")
    graph.add_edge("maybe_summarize", "orchestrator_model")
    graph.add_conditional_edges(
        "orchestrator_model",
        _route_after_model,
        {
            "orchestrator_tools": "orchestrator_tools",
            END: END,
        },
    )
    graph.add_edge("orchestrator_tools", "maybe_summarize")

    return graph.compile(checkpointer=saver)
