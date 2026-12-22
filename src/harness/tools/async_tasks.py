"""Orchestrator tools for launching, checking, updating, listing, and cancelling async sub-agents."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from langchain_core.tools import BaseTool, StructuredTool, tool
from pydantic import BaseModel, Field

from harness.state import AsyncStatus

if TYPE_CHECKING:
    from harness.subagents.registry import SubAgentRegistry


class StartAsyncTaskInput(BaseModel):
    """Arguments to launch a non-blocking background sub-agent on its own thread."""

    subagent_type: str = Field(
        default="general-purpose",
        min_length=1,
        description="Name of the pre-defined sub-agent to run in the background.",
    )
    description: str = Field(
        min_length=1,
        description=(
            "Complete, self-contained instructions for the background sub-agent. "
            "It starts in an isolated context and does not see the parent conversation."
        ),
    )
    context_files: list[str] = Field(
        default_factory=list,
        description="Optional VFS file paths to preload into the sub-agent's prompt.",
    )
    output_path: str = Field(
        default="",
        description="Optional target VFS file path for the sub-agent's deliverable.",
    )


class CheckAsyncTaskInput(BaseModel):
    task_id: str = Field(
        min_length=1,
        description="The full, exact task_id returned by start_async_task (never truncate it).",
    )


class UpdateAsyncTaskInput(BaseModel):
    task_id: str = Field(
        min_length=1,
        description="The full, exact task_id of the background sub-agent to steer/update.",
    )
    message: str = Field(
        min_length=1,
        description="New follow-up or corrective instructions for the sub-agent.",
    )
    strategy: Literal["interrupt", "enqueue"] | None = Field(
        default=None,
        description=(
            "Optional strategy: 'interrupt' stops any active run and restarts with full "
            "history + new instructions; 'enqueue' queues behind the active run."
        ),
    )


class CancelAsyncTaskInput(BaseModel):
    task_id: str = Field(
        min_length=1,
        description="The full, exact task_id of the background sub-agent to cancel.",
    )


class ListAsyncTasksInput(BaseModel):
    status_filter: AsyncStatus | None = Field(
        default=None,
        description="Optional status filter (e.g. 'running', 'success', 'error', 'cancelled').",
    )


def _start_async_placeholder(
    subagent_type: str = "general-purpose",
    description: str = "",
    context_files: list[str] | None = None,
    output_path: str = "",
) -> str:
    del context_files, output_path
    return f"{subagent_type}:{description}"


def build_start_async_task_tool(registry: SubAgentRegistry | None = None) -> BaseTool:
    """Build `start_async_task` schema listing all async-enabled sub-agents."""
    from harness.subagents.registry import get_subagent_registry

    reg = registry or get_subagent_registry()
    catalog = reg.format_agent_catalog(async_only=True)
    description = (
        "Launch a sub-agent asynchronously in the background and return its task_id immediately "
        "so you can continue other work or respond to the user.\n"
        "IMPORTANT: Do NOT call check_async_task right after launching. You will be notified "
        "automatically when tasks finish, or you can check later.\n\n"
        "Available async sub-agents:\n"
        f"{catalog}"
    )
    return StructuredTool.from_function(
        func=_start_async_placeholder,
        name="start_async_task",
        description=description,
        args_schema=StartAsyncTaskInput,
    )


start_async_task_tool: BaseTool = build_start_async_task_tool()


@tool("check_async_task", args_schema=CheckAsyncTaskInput)
def check_async_task_tool(task_id: str) -> str:
    """Fetch live progress, status, and result (or error) for a background async sub-agent.
    Never rely on task statuses mentioned earlier in conversation history—always check live.
    """
    return task_id


@tool("update_async_task", args_schema=UpdateAsyncTaskInput)
def update_async_task_tool(
    task_id: str,
    message: str,
    strategy: Literal["interrupt", "enqueue"] | None = None,
) -> str:
    """Send new or corrective follow-up instructions to a background sub-agent on its thread."""
    del message, strategy
    return task_id


@tool("cancel_async_task", args_schema=CancelAsyncTaskInput)
def cancel_async_task_tool(task_id: str) -> str:
    """Cancel a running or pending background sub-agent task while preserving completed files."""
    return task_id


@tool("list_async_tasks", args_schema=ListAsyncTasksInput)
def list_async_tasks_tool(status_filter: AsyncStatus | None = None) -> str:
    """List tracked background async sub-agent tasks and their current live statuses."""
    return str(status_filter or "all")


def get_async_subagent_tools(registry: SubAgentRegistry | None = None) -> list[BaseTool]:
    """Return all 5 orchestrator tools for managing async background sub-agents."""
    start_tool = start_async_task_tool if registry is None else build_start_async_task_tool(registry)
    return [
        start_tool,
        check_async_task_tool,
        update_async_task_tool,
        cancel_async_task_tool,
        list_async_tasks_tool,
    ]
