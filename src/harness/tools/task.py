"""Orchestrator `task` delegation tool schema inspired by LangChain Deep Agents."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from harness.subagents.registry import SubAgentRegistry


class TaskInput(BaseModel):
    """Arguments for delegating an isolated sub-task to a pre-defined sub-agent."""

    subagent_type: str = Field(
        default="general-purpose",
        min_length=1,
        description=(
            "Name of the pre-defined sub-agent to invoke "
            "(e.g. 'researcher', 'sql_agent', 'general-purpose')."
        ),
    )
    description: str = Field(
        min_length=1,
        description=(
            "Complete, self-contained instructions for the sub-agent. The sub-agent runs in "
            "an isolated context window and does not see the orchestrator's conversation history."
        ),
    )
    context_files: list[str] = Field(
        default_factory=list,
        description=(
            "Optional list of VFS file paths (e.g. ['/src/app.py']) to preload into the "
            "sub-agent's initial prompt context."
        ),
    )
    output_path: str = Field(
        default="",
        description=(
            "Optional target VFS file path where the sub-agent should write its primary deliverable."
        ),
    )
    idempotency_key: str | None = Field(
        default=None,
        description=(
            "Optional deterministic key identifying this sub-task across retries or DAG dependencies."
        ),
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description=(
            "Optional list of sibling `idempotency_key` (or `task_id`) values that must complete "
            "before this sub-task starts executing."
        ),
    )


def _task_placeholder(
    subagent_type: str = "general-purpose",
    description: str = "",
    context_files: list[str] | None = None,
    output_path: str = "",
    idempotency_key: str | None = None,
    depends_on: list[str] | None = None,
) -> str:
    """Schema-only placeholder; actual execution runs via `execute_orchestrator_tool_calls`."""
    del context_files, output_path, idempotency_key, depends_on
    return f"{subagent_type}:{description}"


def build_task_tool(registry: SubAgentRegistry | None = None) -> BaseTool:
    """Build the orchestrator `task` tool with available sub-agents dynamically listed."""
    from harness.subagents.registry import get_subagent_registry

    reg = registry or get_subagent_registry()
    catalog = reg.format_agent_catalog()
    description = (
        "Launch an ephemeral sub-agent in an isolated context window to perform a focused task.\n"
        "To run multiple independent sub-tasks in parallel, issue multiple `task` tool calls "
        "in the same turn.\n\n"
        "Available sub-agents:\n"
        f"{catalog}"
    )
    return StructuredTool.from_function(
        func=_task_placeholder,
        name="task",
        description=description,
        args_schema=TaskInput,
    )


task_tool: BaseTool = build_task_tool()


def get_task_tools(registry: SubAgentRegistry | None = None) -> list[BaseTool]:
    """Return the orchestrator delegation tool list."""
    if registry is None:
        return [task_tool]
    return [build_task_tool(registry)]
