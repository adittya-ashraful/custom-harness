"""Registry pairing tool schemas (BaseTool) with session- and context-aware async executors."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphInterrupt

from harness.core.config import FORBIDDEN_WORKER_TOOLS, RunContext
from harness.filesystem.base import VFSSession
from harness.state import AsyncTaskRecord, VFSRecord
from harness.tools.fs import (
    delete_file_tool,
    edit_file_tool,
    execute_fs_tool,
    glob_tool,
    grep_tool,
    ls_tool,
    read_file_tool,
    write_file_tool,
)
from harness.tools.planning import execute_write_todos, write_todos_tool

if TYPE_CHECKING:
    from harness.core.settings import Settings


ToolContent = str | list[dict[str, Any]]
ToolSource = Literal["native", "mcp"]


def _content_to_text(content: ToolContent) -> str:
    """Convert string or multimodal content blocks to a plain string fallback."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    non_text: dict[str, int] = {}
    for block in content:
        btype = str(block.get("type") or "unknown")
        if btype == "text":
            txt = str(block.get("text") or "").strip()
            if txt:
                parts.append(txt)
        else:
            non_text[btype] = non_text.get(btype, 0) + 1
    if non_text:
        summary = ", ".join(f"{cnt} {kind}" for kind, cnt in sorted(non_text.items()))
        parts.append(f"[multimodal blocks: {summary}]")
    return "\n".join(parts).strip()


@dataclass(slots=True)
class ToolOutcome:
    """Structured return from a tool executor carrying text/multimodal content, artifact, and state updates."""

    content: ToolContent
    state_update: dict[str, Any] = field(default_factory=dict)
    artifact: Any = None
    status: Literal["success", "error"] = "success"

    @property
    def text(self) -> str:
        """Return a plain-text representation of `content`."""
        return _content_to_text(self.content)

    def to_tool_message(
        self,
        *,
        tool_call_id: str,
        name: str | None = None,
    ) -> ToolMessage:
        """Convert this outcome into a LangChain `ToolMessage` preserving multimodal blocks and artifact."""
        kwargs: dict[str, Any] = {
            "content": self.content,
            "tool_call_id": tool_call_id,
            "status": self.status,
        }
        if name:
            kwargs["name"] = name
        if self.artifact is not None:
            kwargs["artifact"] = self.artifact
        return ToolMessage(**kwargs)


@dataclass(slots=True)
class ToolContext:
    """Runtime context provided to tool executors (sync task, async tasks, memory, and MCP tools)."""

    run_ctx: RunContext | None = None
    state_files: dict[str, VFSRecord] = field(default_factory=dict)
    async_tasks: dict[str, AsyncTaskRecord] = field(default_factory=dict)
    approved_calls: list[dict[str, Any]] = field(default_factory=list)
    settings: Settings | None = None
    subagent_registry: Any = None
    task_manager: Any = None
    memory_manager: Any = None
    mcp_manager: Any = None
    subtask_dispatcher: Any = None
    parent_run_id: str | None = None
    model_resolver: Any = None
    tool_call_id: str = ""
    agent_name: str = "orchestrator"
    preauthorized_hitl: dict[str, Any] = field(default_factory=dict)


ToolExecutor = Callable[..., Awaitable[str | ToolOutcome]]


@dataclass(frozen=True, slots=True)
class ToolBinding:
    """Pairs a LangChain tool schema with its session-aware async executor and provenance."""

    name: str
    tool: BaseTool
    executor: ToolExecutor
    worker_allowed: bool = True
    accepts_context: bool = False
    source: ToolSource = "native"
    server_name: str | None = None
    upstream_name: str | None = None
    mcp_annotations: dict[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()


def _make_fs_executor(tool_name: str) -> Callable[[dict[str, Any], VFSSession], Awaitable[str]]:
    async def _run(args: dict[str, Any], session: VFSSession) -> str:
        return await execute_fs_tool(tool_name, args, session)

    return _run


def _wrap_standalone_tool(tool_obj: BaseTool) -> Callable[[dict[str, Any], VFSSession], Awaitable[str]]:
    """Wrap a standard LangChain BaseTool into a session-aware async executor."""

    async def _run(args: dict[str, Any], session: VFSSession) -> str:
        del session
        if hasattr(tool_obj, "ainvoke"):
            res = await tool_obj.ainvoke(args)
        else:
            res = tool_obj.invoke(args)
        return str(res)

    return _run


def _callable_accepts_three_args(fn: Callable[..., Any]) -> bool:
    """Return True if `fn` accepts a 3rd positional argument (ToolContext)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    return has_varargs or len(positional) >= 3


class ToolRegistry:
    """Central registry of available tool schemas and executors for orchestrator and workers."""

    def __init__(self, *, include_delegation: bool = False) -> None:
        self._bindings: dict[str, ToolBinding] = {}
        self._register_defaults()
        if include_delegation:
            self.register_delegation_tools()

    def _register_defaults(self) -> None:
        for tool_obj in (
            ls_tool,
            read_file_tool,
            write_file_tool,
            edit_file_tool,
            glob_tool,
            grep_tool,
        ):
            self.register(
                tool_obj,
                executor=_make_fs_executor(tool_obj.name),
                worker_allowed=True,
            )
        self.register(
            delete_file_tool,
            executor=_make_fs_executor(delete_file_tool.name),
            worker_allowed=False,
        )
        self.register(
            write_todos_tool,
            executor=execute_write_todos,
            worker_allowed=False,
        )
        self._register_web_search_tools()
        self._register_memory_tools()

    def _register_web_search_tools(self) -> None:
        """Register optional Tavily web search tool (available to orchestrator & researcher)."""
        from harness.tools.web_search import execute_web_search, web_search_tool

        self.register(
            web_search_tool,
            executor=execute_web_search,
            worker_allowed=True,
            pass_context=True,
        )

    def _register_memory_tools(self) -> None:
        """Register scoped long-term memory tools (workers may only recall and save own agent memory)."""
        from harness.tools.memory import (
            consolidate_memories_tool,
            delete_memory_tool,
            execute_consolidate_memories,
            execute_delete_memory,
            execute_recall_memory,
            execute_save_memory,
            execute_update_memory,
            recall_memory_tool,
            save_memory_tool,
            update_memory_tool,
        )

        self.register(
            save_memory_tool,
            executor=execute_save_memory,
            worker_allowed=True,
            pass_context=True,
        )
        self.register(
            recall_memory_tool,
            executor=execute_recall_memory,
            worker_allowed=True,
            pass_context=True,
        )
        self.register(
            update_memory_tool,
            executor=execute_update_memory,
            worker_allowed=False,
            pass_context=True,
        )
        self.register(
            delete_memory_tool,
            executor=execute_delete_memory,
            worker_allowed=False,
            pass_context=True,
        )
        self.register(
            consolidate_memories_tool,
            executor=execute_consolidate_memories,
            worker_allowed=False,
            pass_context=True,
        )

    def register_delegation_tools(self, subagent_registry: Any = None) -> None:
        """Register orchestrator-only sync `task` and async background sub-agent tools."""
        from harness.core.spawner import (
            execute_cancel_async_task,
            execute_check_async_task,
            execute_list_async_tasks,
            execute_start_async_task,
            execute_task_tool,
            execute_update_async_task,
        )
        from harness.tools.async_tasks import (
            build_start_async_task_tool,
            cancel_async_task_tool,
            check_async_task_tool,
            list_async_tasks_tool,
            update_async_task_tool,
        )
        from harness.tools.task import build_task_tool

        self.register(
            build_task_tool(subagent_registry),
            executor=execute_task_tool,
            worker_allowed=False,
            pass_context=True,
        )
        self.register(
            build_start_async_task_tool(subagent_registry),
            executor=execute_start_async_task,
            worker_allowed=False,
            pass_context=True,
        )
        self.register(
            check_async_task_tool,
            executor=execute_check_async_task,
            worker_allowed=False,
            pass_context=True,
        )
        self.register(
            update_async_task_tool,
            executor=execute_update_async_task,
            worker_allowed=False,
            pass_context=True,
        )
        self.register(
            cancel_async_task_tool,
            executor=execute_cancel_async_task,
            worker_allowed=False,
            pass_context=True,
        )
        self.register(
            list_async_tasks_tool,
            executor=execute_list_async_tasks,
            worker_allowed=False,
            pass_context=True,
        )

    def register_mcp_management_tools(self) -> None:
        """Register orchestrator-only MCP inspection and tool-refresh tools."""
        from harness.tools.mcp import (
            check_mcp_health_tool,
            execute_check_mcp_health,
            execute_list_mcp_servers,
            execute_refresh_mcp_tools,
            list_mcp_servers_tool,
            refresh_mcp_tools_tool,
        )

        self.register(
            list_mcp_servers_tool,
            executor=execute_list_mcp_servers,
            worker_allowed=False,
            pass_context=True,
        )
        self.register(
            check_mcp_health_tool,
            executor=execute_check_mcp_health,
            worker_allowed=False,
            pass_context=True,
        )
        self.register(
            refresh_mcp_tools_tool,
            executor=execute_refresh_mcp_tools,
            worker_allowed=False,
            pass_context=True,
        )

    def register(
        self,
        tool_obj: BaseTool,
        *,
        executor: Callable[..., Any] | None = None,
        worker_allowed: bool = True,
        pass_context: bool | None = None,
        source: ToolSource = "native",
        server_name: str | None = None,
        upstream_name: str | None = None,
        mcp_annotations: dict[str, Any] | None = None,
        tags: Iterable[str] = (),
    ) -> ToolBinding:
        """Register or replace a tool binding."""
        name = tool_obj.name
        if name in FORBIDDEN_WORKER_TOOLS:
            worker_allowed = False

        if executor is None:
            raw_exec = _wrap_standalone_tool(tool_obj)
            wants_ctx = False
        else:
            raw_exec = executor
            wants_ctx = (
                pass_context if pass_context is not None else _callable_accepts_three_args(raw_exec)
            )

        async def _adapted(
            args: dict[str, Any],
            session: VFSSession,
            ctx: ToolContext | None = None,
        ) -> ToolOutcome:
            if wants_ctx:
                res = raw_exec(args, session, ctx or ToolContext())
            else:
                res = raw_exec(args, session)
            if inspect.isawaitable(res):
                res = await res
            if isinstance(res, ToolOutcome):
                return res
            return ToolOutcome(content=str(res))

        binding = ToolBinding(
            name=name,
            tool=tool_obj,
            executor=_adapted,
            worker_allowed=worker_allowed,
            accepts_context=wants_ctx,
            source=source,
            server_name=server_name,
            upstream_name=upstream_name,
            mcp_annotations=dict(mcp_annotations or {}),
            tags=tuple(str(t) for t in tags),
        )
        self._bindings[name] = binding
        return binding

    def unregister(self, name: str) -> bool:
        """Remove a registered tool by name. Returns True if it existed."""
        return self._bindings.pop(name, None) is not None

    def unregister_server_tools(self, server_name: str) -> list[str]:
        """Remove all dynamically registered MCP tools belonging to `server_name`."""
        to_remove = [
            name
            for name, binding in self._bindings.items()
            if binding.source == "mcp" and binding.server_name == server_name
        ]
        for name in to_remove:
            self._bindings.pop(name, None)
        return sorted(to_remove)

    def get(self, name: str) -> ToolBinding | None:
        return self._bindings.get(name)

    def require(self, name: str) -> ToolBinding:
        binding = self._bindings.get(name)
        if binding is None:
            raise KeyError(f"Unknown tool {name!r}. Registered tools: {sorted(self._bindings)}")
        return binding

    def names(self, *, worker_only: bool = False) -> tuple[str, ...]:
        if worker_only:
            return tuple(sorted(k for k, v in self._bindings.items() if v.worker_allowed))
        return tuple(sorted(self._bindings))

    def native_tool_names(self, *, worker_only: bool = False) -> tuple[str, ...]:
        """Return registered native (non-MCP) tool names."""
        return tuple(
            sorted(
                k
                for k, v in self._bindings.items()
                if v.source == "native" and (not worker_only or v.worker_allowed)
            )
        )

    def mcp_tool_names(self, *, server_name: str | None = None) -> tuple[str, ...]:
        """Return dynamically registered MCP tool names (optionally filtered by server)."""
        return tuple(
            sorted(
                k
                for k, v in self._bindings.items()
                if v.source == "mcp"
                and (server_name is None or v.server_name == server_name)
            )
        )

    def get_tools_for_agent(
        self,
        agent_name: str = "orchestrator",
        *,
        native_tools: Iterable[str] | None = None,
        mcp_manager: Any = None,
        query: str | None = None,
        mcp_limit: int | None = None,
        pinned_mcp_tools: Iterable[str] = (),
        spec_policy: Any = None,
        spec_servers: tuple[str, ...] = (),
        for_worker: bool = False,
    ) -> list[BaseTool]:
        """Return a unified list of native + authorized MCP `BaseTool` schemas for an agent."""
        if native_tools is None:
            resolved_native = list(self.native_tool_names(worker_only=for_worker))
        elif for_worker:
            resolved_native = list(self.validate_worker_tools(native_tools))
        else:
            resolved_native = list(dict.fromkeys(native_tools))

        mcp_names: list[str] = []
        if mcp_manager is not None:
            mcp_names = list(
                mcp_manager.select_mcp_tool_names_for_agent(
                    agent_name,
                    query=query,
                    limit=mcp_limit,
                    pinned_tools=pinned_mcp_tools,
                    spec_policy=spec_policy,
                    spec_servers=spec_servers,
                )
            )
        elif not for_worker:
            # Without an MCPManager, orchestrator sees any manually registered MCP tools.
            mcp_names = list(self.mcp_tool_names())

        combined = list(dict.fromkeys([*resolved_native, *mcp_names]))
        return [self.require(name).tool for name in combined]

    def validate_worker_tools(self, tool_names: Iterable[str]) -> tuple[str, ...]:
        """Validate and deduplicate a sub-agent's allowed tool names."""
        validated: list[str] = []
        for raw_name in tool_names:
            name = str(raw_name).strip()
            if not name:
                continue
            if name in FORBIDDEN_WORKER_TOOLS:
                raise PermissionError(
                    f"Tool {name!r} is restricted to the orchestrator and cannot be assigned to a sub-agent."
                )
            binding = self.require(name)
            if not binding.worker_allowed:
                raise PermissionError(
                    f"Tool {name!r} is not permitted for sub-agent workers."
                )
            if name not in validated:
                validated.append(name)
        return tuple(validated)

    def get_tool_schemas(
        self,
        tool_names: Iterable[str],
        *,
        for_worker: bool = False,
    ) -> list[BaseTool]:
        """Return BaseTool schemas for binding to an LLM."""
        names = self.validate_worker_tools(tool_names) if for_worker else tuple(tool_names)
        return [self.require(name).tool for name in names]

    async def execute_outcome(
        self,
        name: str,
        args: dict[str, Any],
        session: VFSSession,
        *,
        ctx: ToolContext | None = None,
        allowed_tools: Iterable[str] | None = None,
        for_worker: bool = False,
    ) -> ToolOutcome:
        """Execute a tool against `session` and return its full `ToolOutcome`."""
        if allowed_tools is not None and name not in set(allowed_tools):
            raise PermissionError(
                f"Tool {name!r} is not in the allowed toolset {sorted(set(allowed_tools))}."
            )
        if for_worker and name in FORBIDDEN_WORKER_TOOLS:
            raise PermissionError(
                f"Sub-agent worker is forbidden from invoking {name!r}."
            )
        binding = self.require(name)
        if for_worker and not binding.worker_allowed:
            raise PermissionError(
                f"Sub-agent worker is forbidden from invoking {name!r}."
            )
        validated_args = dict(args)
        args_schema = getattr(binding.tool, "args_schema", None)
        if (
            isinstance(args_schema, type)
            and hasattr(args_schema, "model_validate")
            and callable(args_schema.model_validate)
        ):
            model_fields = getattr(args_schema, "model_fields", {})
            # Preserve legacy fallback args (e.g. write_todos {"plan": ...}) only when valid fields absent
            if binding.name == "write_todos" and "content" not in validated_args and "plan" in validated_args:
                validated_args["content"] = validated_args["plan"]
            parsed = args_schema.model_validate(validated_args)
            dumped = parsed.model_dump()
            # Keep any explicitly passed extra keys if schema allows, otherwise use validated fields
            validated_args = {**validated_args, **{k: dumped[k] for k in model_fields if k in dumped}}
        try:
            result = await binding.executor(validated_args, session, ctx)
        except GraphInterrupt:
            raise
        outcome = result if isinstance(result, ToolOutcome) else ToolOutcome(content=str(result))

        # Soft token/char truncation guard preventing oversized tool outputs from crashing providers
        max_chars = (
            ctx.settings.max_tool_output_chars
            if (ctx is not None and ctx.settings is not None)
            else 60000
        )
        if isinstance(outcome.content, str) and len(outcome.content) > max_chars:
            head = max(200, int(max_chars * 0.7))
            tail = max(100, max_chars - head - 200)
            omitted = len(outcome.content) - head - tail
            outcome = ToolOutcome(
                content=(
                    f"{outcome.content[:head]}\n\n"
                    f"... [output truncated: omitted {omitted} chars to protect context window; "
                    "use read_file(offset, limit) or grep for targeted inspection] ...\n\n"
                    f"{outcome.content[-tail:]}"
                ),
                state_update=outcome.state_update,
                artifact=outcome.artifact,
                status=outcome.status,
            )
        return outcome

    async def execute(
        self,
        name: str,
        args: dict[str, Any],
        session: VFSSession,
        *,
        ctx: ToolContext | None = None,
        allowed_tools: Iterable[str] | None = None,
        for_worker: bool = False,
    ) -> str:
        """Execute a tool against `session` and return its string content."""
        outcome = await self.execute_outcome(
            name,
            args,
            session,
            ctx=ctx,
            allowed_tools=allowed_tools,
            for_worker=for_worker,
        )
        return outcome.text


_DEFAULT_TOOL_REGISTRY: ToolRegistry | None = None


def get_tool_registry() -> ToolRegistry:
    """Return the singleton default ToolRegistry."""
    global _DEFAULT_TOOL_REGISTRY
    if _DEFAULT_TOOL_REGISTRY is None:
        _DEFAULT_TOOL_REGISTRY = ToolRegistry()
    return _DEFAULT_TOOL_REGISTRY
