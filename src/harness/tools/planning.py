"""Planning tool for maintaining the /todo.md Markdown checklist."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from harness.core.events import parse_todo_counts
from harness.filesystem.base import VFSSession


class WriteTodosInput(BaseModel):
    content: str = Field(
        min_length=1,
        description=(
            "Full Markdown checklist content for /todo.md using '- [ ] ' for pending "
            "items, '- [~] ' for in-progress items, and '- [x] ' for completed items."
        ),
    )


@tool("write_todos", args_schema=WriteTodosInput)
def write_todos_tool(content: str) -> str:
    """Create or update the orchestrator's /todo.md checklist plan."""
    return content


def get_planning_tools() -> list[BaseTool]:
    """Return planning tool schemas for the orchestrator agent (orchestrator-only)."""
    return [write_todos_tool]


def normalize_todo_markdown(raw: str) -> str:
    """Ensure /todo.md has clean formatting and trailing newline."""
    text = raw.strip()
    if not text:
        raise ValueError("write_todos requires non-empty checklist content.")
    if not text.startswith("#"):
        text = f"# Plan\n\n{text}"
    return f"{text}\n"


async def execute_write_todos(args: dict[str, Any], session: VFSSession) -> str:
    """Write updated checklist to /todo.md via `session` (which emits todo_updated)."""
    raw_value = args.get("content")
    if raw_value is None or not str(raw_value).strip():
        raw_value = args.get("plan")
    raw_content = "" if raw_value is None else str(raw_value)
    if not raw_content.strip():
        raise ValueError("write_todos requires non-empty checklist content.")

    formatted = normalize_todo_markdown(raw_content)
    await session.write_file("/todo.md", formatted)
    counts = parse_todo_counts(formatted)
    if counts["total"] == 0:
        return (
            "Updated /todo.md (0 checklist items parsed). "
            "Warning: no valid Markdown checklist items found; use '- [ ] ' (pending), "
            "'- [~] ' (in progress), or '- [x] ' (completed)."
        )
    return (
        f"Updated /todo.md ({counts['completed']}/{counts['total']} completed, "
        f"{counts['in_progress']} in progress, {counts['pending']} pending)."
    )
