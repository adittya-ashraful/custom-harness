"""Custom Event Catalogue and Emision utilities"""

from __future__ import annotations

from contextvars import ContextVar
from datetime import UTC,datetime
from typing import Any
from langgraph.config import get_stream_writer


# Context variables allowing worker subgraphs to tag every emitted event automatically
_current_task_id: ContextVar[str | None] = ContextVar("harness_task_id", default=None)
_current_role: ContextVar[str | None] = ContextVar("harness_role", default=None)
_current_batch_id: ContextVar[str | None] = ContextVar("harness_batch_id", default=None)
_current_ns: ContextVar[tuple[str, ...]] = ContextVar("harness_ns", default=())





def bind_event_context(
    *,
    task_id: str | None = None,
    role: str | None = None,
    batch_id: str | None = None,
    ns: tuple[str, ...] = (),
) -> tuple[Any, Any, Any, Any]:
    """Bind worker task metadata to contextvars for automatic event attribution."""
    t1 = _current_task_id.set(task_id)
    t2 = _current_role.set(role)
    t3 = _current_batch_id.set(batch_id)
    t4 = _current_ns.set(ns)
    return (t1, t2, t3, t4)


def reset_event_context(tokens: tuple[Any, Any, Any, Any]) -> None:
    """Restore previous contextvar values."""
    t1, t2, t3, t4 = tokens
    _current_task_id.reset(t1)
    _current_role.reset(t2)
    _current_batch_id.reset(t3)
    _current_ns.reset(t4)


def emit_custom_event(
    event_name: str,
    data: dict[str, Any] | None = None,
    *,
    task_id: str | None = None,
    role: str | None = None,
    batch_id: str | None = None,
    ns: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:

    resolved_task_id = task_id if task_id is not None else _current_task_id.get()
    resolved_role = role if role is not None else _current_role.get()
    resolved_batch_id = batch_id if batch_id is not None else _current_batch_id.get()
    resolved_ns = list(ns) if ns is not None else list(_current_ns.get())

    payload = {
        "event": event_name,
        "ts": datetime.now(UTC).isoformat(),
        "task_id": resolved_task_id,
        "role": resolved_role,
        "batch_id": resolved_batch_id,
        "ns": resolved_ns,
        "data": data if data is not None else {},
    }

    try:
        writer = get_stream_writer()
        if writer is not None:
            writer(payload)
    except Exception:
        pass

    return payload


def parse_todo_counts(content: str) -> dict[str, int]:
    """Count total, completed, in-progress, and pending checklist items in /todo.md.

    Ignores Markdown fenced code blocks (backtick or tilde fences) so code examples
    are never miscounted as checklist items.
    """
    completed = 0
    in_progress = 0
    pending = 0
    in_fence = False
    fence_marker = ""

    for raw_line in content.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
                fence_marker = ""
            continue
        if in_fence:
            continue

        lowered = stripped.lower()
        if lowered.startswith(("- [x]", "* [x]")):
            completed += 1
        elif lowered.startswith(("- [~]", "* [~]")):
            in_progress += 1
        elif lowered.startswith(("- [ ]", "* [ ]")):
            pending += 1

    return {
        "total": completed + in_progress + pending,
        "completed": completed,
        "in_progress": in_progress,
        "pending": pending,
    }