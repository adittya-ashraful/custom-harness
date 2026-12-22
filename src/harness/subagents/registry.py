"""Pre-defined, custom, and compiled SubAgentSpec registry inspired by LangChain Deep Agents."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.tools import BaseTool
from pydantic import BaseModel

from harness.core.config import FORBIDDEN_WORKER_TOOLS, validate_safe_identifier

if TYPE_CHECKING:
    from harness.state import SubTask
    from harness.tools.registry import ToolRegistry

InputMapper = Callable[["SubTask"], dict[str, Any]]
FollowupMapper = Callable[[str, dict[str, Any]], dict[str, Any]]
OutputMapper = Callable[[dict[str, Any]], str]

GENERAL_PURPOSE_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "prompts" / "subagents" / "general_purpose.md"
)

DEFAULT_GENERAL_PURPOSE_PROMPT = (
    "You are a general-purpose sub-agent executing an isolated delegated task.\n"
    "Complete the assigned task autonomously using your available virtual file system tools, "
    "write any requested output files, and return a clear, concise final report to the orchestrator."
)


def load_subagent_prompt(prompt_path: Path | str | None, fallback: str) -> str:
    """Load a sub-agent system prompt from a Markdown file if non-empty, else return fallback."""
    if prompt_path is not None:
        path = Path(prompt_path)
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
    return fallback


@dataclass(frozen=True, slots=True)
class SubAgentSpec:
    """Declarative specification for an isolated sub-agent executed by the shared WorkerGraph.

    Mirrors Deep Agents' dictionary/spec model:
    - `name`: Unique identifier used by the orchestrator in `task(subagent_type=...)`.
    - `description`: Action-oriented description shown in delegation tool schemas.
    - `system_prompt`: Dedicated instructions for this sub-agent's isolated context window.
    - `tools`: Tuple of tool names from ToolRegistry available to this sub-agent.
    - `model`: Optional model override (e.g. 'openai:gpt-4.1-mini'); defaults to Settings.worker_model.
    - `response_format`: Optional Pydantic schema for structured JSON output.
    - `max_steps`: Optional recursion/step cap; defaults to Settings.worker_recursion_limit.
    - `async_enabled`: Whether this sub-agent may be launched via `start_async_task`.
    - `update_strategy`: Optional per-subagent override ('interrupt' or 'enqueue').
    """

    name: str
    description: str
    system_prompt: str
    tools: tuple[str, ...] = ("ls", "read_file", "write_file", "edit_file")
    model: str | None = None
    response_format: type[BaseModel] | None = None
    max_steps: int | None = None
    async_enabled: bool = True
    update_strategy: Literal["interrupt", "enqueue"] | None = None
    mcp_servers: tuple[str, ...] = ()
    mcp_policy: Any = None

    def __post_init__(self) -> None:
        validate_safe_identifier(self.name, "subagent.name")
        if self.name == "orchestrator":
            raise ValueError("Sub-agent name 'orchestrator' is reserved.")
        if not self.description or not self.description.strip():
            raise ValueError(f"SubAgentSpec {self.name!r} requires a non-empty description.")
        if not self.system_prompt or not self.system_prompt.strip():
            raise ValueError(f"SubAgentSpec {self.name!r} requires a non-empty system_prompt.")
        for tool_name in self.tools:
            if tool_name in FORBIDDEN_WORKER_TOOLS:
                raise PermissionError(
                    f"SubAgentSpec {self.name!r} cannot include orchestrator-only tool {tool_name!r}."
                )
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError(f"SubAgentSpec {self.name!r} max_steps must be >= 1.")
        if self.update_strategy is not None and self.update_strategy not in ("interrupt", "enqueue"):
            raise ValueError(
                f"SubAgentSpec {self.name!r} invalid update_strategy {self.update_strategy!r}; "
                "must be 'interrupt' or 'enqueue'."
            )


@dataclass(frozen=True, slots=True)
class CompiledSubAgentSpec:
    """Pre-compiled custom LangGraph sub-agent with its own State, nodes, and tools.

    Mirrors LangChain Deep Agents' `CompiledSubAgent`:
    - `name`: Unique identifier used in `task` and `start_async_task`.
    - `description`: Action-oriented description shown in delegation tool schemas.
    - `runnable`: A compiled LangGraph graph (`StateGraph(...).compile(...)`) or async Runnable.
    - `async_enabled`: Whether this sub-agent may be launched via `start_async_task`.
    - `update_strategy`: Optional per-subagent override ('interrupt' or 'enqueue').
    - `input_mapper`: Optional `(SubTask) -> dict` adapter for graphs with non-`messages` state.
    - `followup_mapper`: Optional `(message, prior_state) -> dict` adapter for `update_async_task`.
    - `output_mapper`: Optional `(final_state) -> str` adapter to extract the final report.
    """

    name: str
    description: str
    runnable: Any
    async_enabled: bool = True
    update_strategy: Literal["interrupt", "enqueue"] | None = None
    input_mapper: InputMapper | None = None
    followup_mapper: FollowupMapper | None = None
    output_mapper: OutputMapper | None = None

    def __post_init__(self) -> None:
        validate_safe_identifier(self.name, "subagent.name")
        if self.name == "orchestrator":
            raise ValueError("Sub-agent name 'orchestrator' is reserved.")
        if not self.description or not self.description.strip():
            raise ValueError(f"CompiledSubAgentSpec {self.name!r} requires a non-empty description.")
        if self.runnable is None or (
            not hasattr(self.runnable, "ainvoke") and not hasattr(self.runnable, "invoke")
        ):
            raise TypeError(
                f"CompiledSubAgentSpec {self.name!r} runnable must be a compiled LangGraph graph "
                "or LangChain Runnable with ainvoke/invoke."
            )
        if self.update_strategy is not None and self.update_strategy not in ("interrupt", "enqueue"):
            raise ValueError(
                f"CompiledSubAgentSpec {self.name!r} invalid update_strategy {self.update_strategy!r}; "
                "must be 'interrupt' or 'enqueue'."
            )


RegisteredSubAgent = SubAgentSpec | CompiledSubAgentSpec


GENERAL_PURPOSE_SPEC = SubAgentSpec(
    name="general-purpose",
    description=(
        "General-purpose sub-agent for isolated multi-step tasks, file exploration, "
        "analysis, and artifact generation."
    ),
    system_prompt=load_subagent_prompt(GENERAL_PURPOSE_PROMPT_PATH, DEFAULT_GENERAL_PURPOSE_PROMPT),
    tools=(
        "ls",
        "read_file",
        "write_file",
        "edit_file",
        "glob",
        "grep",
        "recall_memory",
        "save_memory",
    ),
)


def coerce_subagent_spec(
    spec: RegisteredSubAgent | Mapping[str, Any],
    *,
    tool_registry: ToolRegistry | None = None,
) -> RegisteredSubAgent:
    """Convert a SubAgentSpec, CompiledSubAgentSpec, or Deep Agents-style dict into a spec.

    - Dicts containing `"runnable"` become `CompiledSubAgentSpec`.
    - Dicts without `"runnable"` become `SubAgentSpec`; any `BaseTool` entries in
      `tools` are automatically registered in `tool_registry` and referenced by name.
    """
    from harness.tools.registry import get_tool_registry

    if isinstance(spec, CompiledSubAgentSpec):
        return spec

    t_reg = tool_registry or get_tool_registry()
    if isinstance(spec, SubAgentSpec):
        t_reg.validate_worker_tools(spec.tools)
        return spec

    if not isinstance(spec, Mapping):
        raise TypeError(
            f"Expected SubAgentSpec, CompiledSubAgentSpec, or mapping, got {type(spec).__name__}."
        )

    if "runnable" in spec:
        return CompiledSubAgentSpec(
            name=str(spec["name"]).strip(),
            description=str(spec["description"]).strip(),
            runnable=spec["runnable"],
            async_enabled=bool(spec.get("async_enabled", True)),
            update_strategy=spec.get("update_strategy"),
            input_mapper=spec.get("input_mapper"),
            followup_mapper=spec.get("followup_mapper"),
            output_mapper=spec.get("output_mapper"),
        )

    name = str(spec["name"]).strip()
    description = str(spec["description"]).strip()
    system_prompt = str(spec.get("system_prompt") or DEFAULT_GENERAL_PURPOSE_PROMPT).strip()
    raw_tools = spec.get("tools", ("ls", "read_file", "write_file", "edit_file"))

    tool_names: list[str] = []
    for item in raw_tools:
        if isinstance(item, BaseTool):
            t_reg.register(item, worker_allowed=True)
            tool_names.append(item.name)
        elif isinstance(item, str):
            tool_names.append(item.strip())
        else:
            raise TypeError(
                f"Invalid tool entry {item!r} in sub-agent {name!r}; expected tool name or BaseTool."
            )

    validated_tools = t_reg.validate_worker_tools(tool_names)
    model = spec.get("model")
    response_format = spec.get("response_format")
    max_steps = spec.get("max_steps")
    async_enabled = bool(spec.get("async_enabled", True))
    update_strategy = spec.get("update_strategy")
    raw_mcp_servers = spec.get("mcp_servers", ())
    mcp_servers = tuple(str(s).strip() for s in raw_mcp_servers if str(s).strip())
    mcp_policy = spec.get("mcp_policy")

    return SubAgentSpec(
        name=name,
        description=description,
        system_prompt=system_prompt,
        tools=validated_tools,
        model=str(model) if model is not None else None,
        response_format=response_format,
        max_steps=int(max_steps) if max_steps is not None else None,
        async_enabled=async_enabled,
        update_strategy=update_strategy,
        mcp_servers=mcp_servers,
        mcp_policy=mcp_policy,
    )


class SubAgentRegistry:
    """Registry of pre-defined, declarative, and compiled custom sub-agents."""

    def __init__(
        self,
        specs: Iterable[RegisteredSubAgent | Mapping[str, Any]] | None = None,
        *,
        tool_registry: ToolRegistry | None = None,
        include_defaults: bool = True,
    ) -> None:
        from harness.tools.registry import get_tool_registry

        self._tool_registry = tool_registry or get_tool_registry()
        self._specs: dict[str, RegisteredSubAgent] = {}
        if include_defaults:
            from harness.subagents.researcher import RESEARCHER_SPEC
            from harness.subagents.sql_agent import SQL_SUBAGENT_SPEC

            for default_spec in (
                GENERAL_PURPOSE_SPEC,
                RESEARCHER_SPEC,
                SQL_SUBAGENT_SPEC,
            ):
                self.register(default_spec)
        if specs is not None:
            for item in specs:
                self.register(item)

    @property
    def tool_registry(self) -> ToolRegistry:
        return self._tool_registry

    def register(self, spec: RegisteredSubAgent | Mapping[str, Any]) -> RegisteredSubAgent:
        """Register or override a sub-agent specification."""
        validated = coerce_subagent_spec(spec, tool_registry=self._tool_registry)
        self._specs[validated.name] = validated
        return validated

    def get(self, name: str) -> RegisteredSubAgent | None:
        return self._specs.get(name)

    def require(self, name: str) -> RegisteredSubAgent:
        spec = self._specs.get(name)
        if spec is None:
            available = ", ".join(self.names())
            raise KeyError(f"Unknown subagent_type {name!r}. Available sub-agents: {available}")
        return spec

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def list_specs(self) -> list[RegisteredSubAgent]:
        return list(self._specs.values())

    def format_agent_catalog(self, *, async_only: bool = False) -> str:
        """Format available sub-agents as Markdown bullet points for prompt/tool descriptions."""
        lines: list[str] = []
        for spec in self._specs.values():
            if async_only and not spec.async_enabled:
                continue
            if isinstance(spec, CompiledSubAgentSpec):
                lines.append(f"- `{spec.name}`: {spec.description} (compiled workflow)")
            else:
                tools_str = ", ".join(spec.tools) if spec.tools else "none"
                lines.append(f"- `{spec.name}`: {spec.description} (tools: {tools_str})")
        return "\n".join(lines)


_DEFAULT_SUBAGENT_REGISTRY: SubAgentRegistry | None = None


def get_subagent_registry() -> SubAgentRegistry:
    """Return the default SubAgentRegistry containing general-purpose, researcher, and sql_agent."""
    global _DEFAULT_SUBAGENT_REGISTRY
    if _DEFAULT_SUBAGENT_REGISTRY is None:
        _DEFAULT_SUBAGENT_REGISTRY = SubAgentRegistry()
    return _DEFAULT_SUBAGENT_REGISTRY
