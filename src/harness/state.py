"""Graph State Schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal, TypedDict, TypeGuard

from langchain.messages import AnyMessage
from langgraph.graph.message import add_messages


class FileEntry(TypedDict):
    """Live file record in the virtual file system."""

    content: str
    updated_at: str
    writer: str


class Tombstone(TypedDict):
    """Deletion tombstone record that propagates through the VFS reducer."""

    deleted: Literal[True]
    deleted_at: str
    writer: str


# Why doesn't `del dict[path]` work?
# In LangGraph, state updates are merged using a reducer ({**left, **right}).
# If you use `del vfs[path]`, the deleted key is simply missing from the returned right
# dictionary, so the old value from left remains.
# Solution: Use a Tombstone record to mark the file as deleted instead of removing the key.

VFSRecord = FileEntry | Tombstone


def is_tombstone(record: VFSRecord | dict[str, Any] | None) -> TypeGuard[Tombstone]:
    return isinstance(record, dict) and record.get("deleted") is True


def is_live_file(record: VFSRecord | dict[str, Any] | None) -> TypeGuard[FileEntry]:
    return (
        isinstance(record, dict)
        and record.get("deleted") is not True
        and isinstance(record.get("content"), str)
    )


def make_file_entry(content: str, writer: str = "orchestrator") -> FileEntry:
    """Create a live VFS FileEntry record."""
    return {
        "content": content,
        "updated_at": datetime.now(UTC).isoformat(),
        "writer": writer,
    }


def make_tombstone(writer: str = "orchestrator") -> Tombstone:
    """Create a VFS Tombstone deletion record."""
    return {
        "deleted": True,
        "deleted_at": datetime.now(UTC).isoformat(),
        "writer": writer,
    }


def merge_files(
    left: dict[str, VFSRecord] | None,
    right: dict[str, VFSRecord] | None,
) -> dict[str, VFSRecord]:
    """Pure, deterministic VFS state reducer supporting additions, updates, and tombstones."""
    merged: dict[str, VFSRecord] = {}

    if left:
        for path, entry in left.items():
            merged[path] = dict(entry)  # type: ignore[assignment]
    if right:
        for path, entry in right.items():
            merged[path] = dict(entry)  # type: ignore[assignment]
    return merged


class SubTask(TypedDict):
    """Materialized sub-task dispatched to an isolated worker execution."""

    task_id: str
    tool_call_id: str
    subagent_type: str
    description: str
    context_files: list[str]
    output_path: str
    base_files: dict[str, VFSRecord]


class WorkerResult(TypedDict):
    """Structured output returned by an isolated worker execution."""

    task_id: str
    tool_call_id: str
    subagent_type: str
    status: Literal["success", "failed", "timeout", "rejected", "waiting"]
    summary: str
    structured: dict[str, Any] | None
    files_changed: list[str]
    delta: dict[str, VFSRecord]
    error: str | None
    duration_s: float


AsyncStatus = Literal[
    "pending",
    "running",
    "success",
    "error",
    "timeout",
    "cancelled",
    "interrupted",
    "waiting",
]


class AsyncTaskRecord(TypedDict):
    """Metadata and live progress for a background async sub-agent task."""

    task_id: str
    subagent_type: str
    description: str
    status: AsyncStatus
    steps: int
    last_action: str
    created_at: str
    last_checked_at: str | None
    last_updated_at: str
    base_versions: dict[str, str]
    result_summary: str | None
    structured: dict[str, Any] | None
    error: str | None
    files_changed: list[str]
    delivered: bool


def merge_async_tasks(
    left: dict[str, AsyncTaskRecord] | None,
    right: dict[str, AsyncTaskRecord] | None,
) -> dict[str, AsyncTaskRecord]:
    """Deterministic reducer for tracked background sub-agent tasks keyed by task_id."""
    merged: dict[str, AsyncTaskRecord] = {}
    if left:
        for task_id, rec in left.items():
            merged[task_id] = dict(rec)  # type: ignore[assignment]
    if right:
        for task_id, rec in right.items():
            merged[task_id] = dict(rec)  # type: ignore[assignment]
    return merged


class HarnessState(TypedDict):
    """Top-level orchestrator state."""

    messages: Annotated[list[AnyMessage], add_messages]
    files: Annotated[dict[str, VFSRecord], merge_files]
    summary: str
    vfs_backend: Literal["memory"] | None
    approved_calls: list[dict[str, Any]]
    async_tasks: Annotated[dict[str, AsyncTaskRecord], merge_async_tasks]


class WorkerState(TypedDict):
    """Isolated, checkpointable state for an individual sub-agent worker graph."""

    messages: Annotated[list[AnyMessage], add_messages]
    subagent_type: str
    task_id: str
    output_path: str
    base_files: dict[str, VFSRecord]
    delta: Annotated[dict[str, VFSRecord], merge_files]
    steps: int
    max_steps: int
    last_action: str
    final_summary: str
    structured: dict[str, Any] | None
