"""High-level OrchestratorAgent runtime facade driving the LangGraph Harness."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from harness.core.config import validate_safe_identifier
from harness.core.events import parse_todo_counts
from harness.core.paths import assert_no_path_collision, normalize_vfs_path
from harness.core.settings import Settings
from harness.core.spawner import AsyncTaskManager
from harness.graph import SYSTEM_PROMPT_PATH, build_harness_graph, load_system_prompt
from harness.mcp.config import MCPServerConfig
from harness.mcp.manager import MCPManager
from harness.memory.manager import MemoryManager
from harness.memory.store import MemoryPersistenceManager
from harness.state import AsyncTaskRecord, VFSRecord, is_live_file, make_file_entry
from harness.subagents.registry import SubAgentRegistry
from harness.subagents.worker import ModelResolver
from harness.tools.registry import ToolRegistry


def _extract_final_response(messages: list[AnyMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            content = getattr(msg, "content", "")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                parts = [
                    str(b.get("text") or "")
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                return "\n".join(p for p in parts if p).strip()
            return str(content).strip()
    return ""


def _extract_interrupt_payloads(raw_state: dict[str, Any]) -> list[Any]:
    raw_interrupts = raw_state.get("__interrupt__")
    if not raw_interrupts:
        return []
    payloads: list[Any] = []
    for item in raw_interrupts:
        if hasattr(item, "value"):
            payloads.append(item.value)
        else:
            payloads.append(item)
    return payloads


@dataclass(slots=True)
class OrchestratorRunResult:
    """Structured outcome returned by `OrchestratorAgent.ainvoke()` and `aresume()`."""

    thread_id: str
    user_id: str
    response: str
    messages: list[AnyMessage] = field(default_factory=list)
    files: dict[str, VFSRecord] = field(default_factory=dict)
    async_tasks: dict[str, AsyncTaskRecord] = field(default_factory=dict)
    summary: str = ""
    interrupted: bool = False
    interrupts: list[Any] = field(default_factory=list)
    raw_state: dict[str, Any] = field(default_factory=dict)

    @property
    def live_files(self) -> dict[str, str]:
        """Return `{path: content}` for all live (non-deleted) files in VFS."""
        return {
            path: rec["content"]
            for path, rec in self.files.items()
            if is_live_file(rec)
        }


class OrchestratorAgent:
    """High-level async lifecycle and execution facade for the Main Orchestrator Harness.

    Wires together:
    - `MemoryPersistenceManager` (`AsyncPostgresSaver` + `AsyncPostgresStore` or in-memory fallback)
    - `MemoryManager` (`user` and `agent` scopes)
    - `ToolRegistry` (native FS, planning, memory, sync/async delegation, MCP inspection, and dynamic MCP tools)
    - `SubAgentRegistry` (`general-purpose`, `researcher`, `sql_agent`, plus custom specs)
    - `AsyncTaskManager` (background sub-agents persisted in `BaseStore`)
    - `MCPManager` (multi-server MCP 2.0 connections, ACL, HITL, health monitoring)
    - Compiled LangGraph orchestrator graph from `harness.graph.build_harness_graph()`

    Supports both `async with OrchestratorAgent(...) as agent:` and explicit
    `await agent.startup()` / `await agent.shutdown()`.
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        tool_registry: ToolRegistry | None = None,
        subagent_registry: SubAgentRegistry | None = None,
        model_resolver: ModelResolver | BaseChatModel | None = None,
        summary_model: BaseChatModel | None = None,
        persistence: MemoryPersistenceManager | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        store: BaseStore | None = None,
        mcp_manager: MCPManager | None = None,
        initial_mcp_servers: Iterable[MCPServerConfig] | None = None,
        enable_persistence: bool = True,
        enable_mcp: bool = True,
        enable_vector_index: bool = True,
        start_health_monitor: bool = False,
        system_prompt: str | None = None,
        prompt_path: Path | str = SYSTEM_PROMPT_PATH,
        emit_events: bool = True,
    ) -> None:
        self._settings = settings or Settings()
        self._tool_registry = tool_registry or ToolRegistry(include_delegation=False)
        self._subagent_registry = subagent_registry or SubAgentRegistry(
            tool_registry=self._tool_registry
        )
        self._tool_registry.register_delegation_tools(self._subagent_registry)
        self._tool_registry.register_mcp_management_tools()

        self._model_resolver = model_resolver
        self._summary_model = summary_model
        self._system_prompt = system_prompt
        self._prompt_path = prompt_path
        self._emit_events = emit_events

        self._persistence = persistence
        self._owns_persistence = persistence is None and enable_persistence
        self._enable_persistence = enable_persistence or (persistence is not None)
        self._enable_vector_index = enable_vector_index
        self._custom_checkpointer = checkpointer
        self._custom_store = store

        self._mcp_manager = mcp_manager
        self._owns_mcp = mcp_manager is None and enable_mcp
        self._enable_mcp = enable_mcp or (mcp_manager is not None)
        self._initial_mcp_servers = list(initial_mcp_servers or [])
        self._start_health_monitor = start_health_monitor

        self._checkpointer: BaseCheckpointSaver | None = None
        self._store: BaseStore | None = None
        self._memory_manager: MemoryManager | None = None
        self._task_manager: AsyncTaskManager | None = None
        self._graph: CompiledStateGraph | None = None
        self._started = False

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def tool_registry(self) -> ToolRegistry:
        return self._tool_registry

    @property
    def subagent_registry(self) -> SubAgentRegistry:
        return self._subagent_registry

    @property
    def memory_manager(self) -> MemoryManager:
        if self._memory_manager is None:
            raise RuntimeError("OrchestratorAgent is not started. Call startup() first.")
        return self._memory_manager

    @property
    def task_manager(self) -> AsyncTaskManager:
        if self._task_manager is None:
            raise RuntimeError("OrchestratorAgent is not started. Call startup() first.")
        return self._task_manager

    @property
    def mcp_manager(self) -> MCPManager | None:
        return self._mcp_manager

    @property
    def graph(self) -> CompiledStateGraph:
        if self._graph is None:
            raise RuntimeError("OrchestratorAgent is not started. Call startup() first.")
        return self._graph

    @property
    def is_started(self) -> bool:
        return self._started

    def rendered_system_prompt(self) -> str:
        """Return the rendered system prompt currently configured for this orchestrator."""
        if self._system_prompt is not None and self._system_prompt.strip():
            return self._system_prompt.strip()
        return load_system_prompt(self._prompt_path, subagent_registry=self._subagent_registry)

    async def startup(self) -> OrchestratorAgent:
        """Initialize persistence, memory, MCP servers, async task manager, and compile graph."""
        if self._started:
            return self

        # 1. Persistence (Checkpointer + BaseStore)
        if self._custom_checkpointer is not None and self._custom_store is not None:
            self._checkpointer = self._custom_checkpointer
            self._store = self._custom_store
        elif self._enable_persistence:
            if self._persistence is None:
                self._persistence = MemoryPersistenceManager(
                    self._settings,
                    enable_vector_index=self._enable_vector_index,
                )
            if not self._persistence.is_ready:
                await self._persistence.startup()
            self._checkpointer = self._custom_checkpointer or self._persistence.checkpointer
            self._store = self._custom_store or self._persistence.store
        else:
            self._checkpointer = self._custom_checkpointer or MemorySaver()
            self._store = self._custom_store or InMemoryStore()

        self._memory_manager = MemoryManager(self._store, settings=self._settings)

        # Inject shared checkpointer into default LazySQLSubAgentRunnable to prevent MemorySaver leaks
        sql_spec = self._subagent_registry.get("sql_agent")
        if sql_spec is not None and hasattr(getattr(sql_spec, "runnable", None), "bind_checkpointer"):
            sql_spec.runnable.bind_checkpointer(self._checkpointer)

        # 2. MCP 2.0 Manager
        if self._enable_mcp:
            if self._mcp_manager is None:
                self._mcp_manager = MCPManager(
                    self._settings,
                    servers=self._initial_mcp_servers,
                    tool_registry=self._tool_registry,
                    token_store=self._store,
                    start_health_monitor=self._start_health_monitor,
                )
            if not self._mcp_manager.is_started:
                await self._mcp_manager.startup()

        # 3. Async Background Sub-Agent Manager
        self._task_manager = AsyncTaskManager(
            settings=self._settings,
            subagent_registry=self._subagent_registry,
            model_resolver=self._model_resolver,
            checkpointer=self._checkpointer,
            langgraph_store=self._store,
            memory_manager=self._memory_manager,
            mcp_manager=self._mcp_manager,
        )

        # 4. Compile Main LangGraph Orchestrator from `harness.graph`
        self._graph = build_harness_graph(
            settings=self._settings,
            tool_registry=self._tool_registry,
            subagent_registry=self._subagent_registry,
            model_resolver=self._model_resolver,
            summary_model=self._summary_model,
            checkpointer=self._checkpointer,
            task_manager=self._task_manager,
            memory_manager=self._memory_manager,
            mcp_manager=self._mcp_manager,
            system_prompt=self._system_prompt,
            prompt_path=self._prompt_path,
            emit_events=self._emit_events,
        )
        self._started = True
        return self

    async def shutdown(self) -> None:
        """Cleanly shut down background tasks, MCP servers, and owned persistence pools."""
        if self._task_manager is not None:
            await self._task_manager.shutdown()
            self._task_manager = None
        if self._owns_mcp and self._mcp_manager is not None:
            await self._mcp_manager.shutdown()
            self._mcp_manager = None
        if self._owns_persistence and self._persistence is not None and self._persistence.is_ready:
            await self._persistence.shutdown()
            self._persistence = None
        try:
            from harness.subagents.sql_agent.database import dispose_shared_db_engine

            await dispose_shared_db_engine()
        except Exception:
            pass
        self._graph = None
        self._started = False

    async def __aenter__(self) -> OrchestratorAgent:
        return await self.startup()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        await self.shutdown()

    def _build_run_config(
        self,
        *,
        thread_id: str,
        user_id: str = "default_user",
        recursion_limit: int | None = None,
    ) -> dict[str, Any]:
        clean_tid = validate_safe_identifier(thread_id, "thread_id")
        clean_uid = validate_safe_identifier(user_id, "user_id")
        limit = recursion_limit or max(25, self._settings.orchestrator_recursion_limit * 3 + 5)
        return {
            "configurable": {
                "thread_id": clean_tid,
                "user_id": clean_uid,
            },
            "recursion_limit": limit,
        }

    def _build_input_payload(
        self,
        user_input: str | AnyMessage | list[AnyMessage],
        *,
        initial_files: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        if isinstance(user_input, str):
            msgs: list[AnyMessage] = [HumanMessage(content=user_input)]
        elif isinstance(user_input, list):
            msgs = list(user_input)
        else:
            msgs = [user_input]

        payload: dict[str, Any] = {"messages": msgs}
        if initial_files:
            norm_files: dict[str, VFSRecord] = {}
            for path, content in initial_files.items():
                norm_path = normalize_vfs_path(str(path), default_dir="/")
                assert_no_path_collision(norm_path, norm_files.keys())
                norm_files[norm_path] = make_file_entry(content, writer="user")
            payload["files"] = norm_files
        return payload

    def _to_run_result(
        self,
        raw_state: dict[str, Any],
        *,
        thread_id: str,
        user_id: str,
    ) -> OrchestratorRunResult:
        interrupts = _extract_interrupt_payloads(raw_state)
        messages = list(raw_state.get("messages") or [])
        response = "" if interrupts else _extract_final_response(messages)
        return OrchestratorRunResult(
            thread_id=thread_id,
            user_id=user_id,
            response=response,
            messages=messages,
            files=dict(raw_state.get("files") or {}),
            async_tasks=dict(raw_state.get("async_tasks") or {}),
            summary=str(raw_state.get("summary") or ""),
            interrupted=bool(interrupts),
            interrupts=interrupts,
            raw_state=dict(raw_state),
        )

    async def ainvoke(
        self,
        user_input: str | AnyMessage | list[AnyMessage],
        *,
        thread_id: str,
        user_id: str = "default_user",
        initial_files: dict[str, str] | None = None,
        recursion_limit: int | None = None,
    ) -> OrchestratorRunResult:
        """Run one orchestrator turn on `thread_id` and return a structured result."""
        if not self._started:
            await self.startup()
        run_cfg = self._build_run_config(
            thread_id=thread_id,
            user_id=user_id,
            recursion_limit=recursion_limit,
        )
        payload = self._build_input_payload(user_input, initial_files=initial_files)
        raw_state = await self.graph.ainvoke(payload, config=run_cfg)
        return self._to_run_result(raw_state, thread_id=thread_id, user_id=user_id)

    async def aresume(
        self,
        resume_value: Any,
        *,
        thread_id: str,
        user_id: str = "default_user",
        recursion_limit: int | None = None,
    ) -> OrchestratorRunResult:
        """Resume a thread paused on a LangGraph `interrupt()` (MCP HITL approval or elicitation)."""
        if not self._started:
            await self.startup()
        run_cfg = self._build_run_config(
            thread_id=thread_id,
            user_id=user_id,
            recursion_limit=recursion_limit,
        )
        raw_state = await self.graph.ainvoke(Command(resume=resume_value), config=run_cfg)
        return self._to_run_result(raw_state, thread_id=thread_id, user_id=user_id)

    async def astream(
        self,
        user_input: str | AnyMessage | list[AnyMessage],
        *,
        thread_id: str,
        user_id: str = "default_user",
        initial_files: dict[str, str] | None = None,
        stream_mode: str | list[str] | tuple[str, ...] = ("updates", "custom"),
        recursion_limit: int | None = None,
    ) -> AsyncIterator[Any]:
        """Stream state updates and custom harness events for a thread run."""
        if not self._started:
            await self.startup()
        run_cfg = self._build_run_config(
            thread_id=thread_id,
            user_id=user_id,
            recursion_limit=recursion_limit,
        )
        payload = self._build_input_payload(user_input, initial_files=initial_files)
        mode_arg: Any = list(stream_mode) if isinstance(stream_mode, tuple) else stream_mode
        async for chunk in self.graph.astream(payload, config=run_cfg, stream_mode=mode_arg):
            yield chunk

    async def get_state(
        self,
        *,
        thread_id: str,
        user_id: str = "default_user",
    ) -> dict[str, Any]:
        """Return the current checkpointed state values dictionary for `thread_id`."""
        if not self._started:
            await self.startup()
        run_cfg = self._build_run_config(thread_id=thread_id, user_id=user_id)
        snap = await self.graph.aget_state(run_cfg)
        values = getattr(snap, "values", None)
        return dict(values) if isinstance(values, dict) else {}

    async def get_files(
        self,
        *,
        thread_id: str,
        user_id: str = "default_user",
    ) -> dict[str, str]:
        """Return `{path: content}` for all live VFS files checkpointed on `thread_id`."""
        vals = await self.get_state(thread_id=thread_id, user_id=user_id)
        files = vals.get("files") or {}
        return {
            path: rec["content"]
            for path, rec in files.items()
            if is_live_file(rec)
        }

    async def get_todos(
        self,
        *,
        thread_id: str,
        user_id: str = "default_user",
    ) -> dict[str, Any]:
        """Return `/todo.md` content and parsed checklist counts for `thread_id`."""
        live = await self.get_files(thread_id=thread_id, user_id=user_id)
        content = live.get("/todo.md", "")
        return {
            "content": content,
            "counts": parse_todo_counts(content) if content else {
                "total": 0,
                "completed": 0,
                "in_progress": 0,
                "pending": 0,
            },
        }


__all__ = [
    "OrchestratorAgent",
    "OrchestratorRunResult",
    "SYSTEM_PROMPT_PATH",
    "build_harness_graph",
    "load_system_prompt",
]
