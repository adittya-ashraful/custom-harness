"""Structured aggregation of completed durable subtasks for parent LangGraph resume."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from harness.agent_server.subtasks.models import SubtaskRecord
from harness.core.spawner import merge_worker_deltas
from harness.state import VFSRecord


class SubtaskAggregator:
    """Combines completed subtask results and VFS deltas into a deterministic parent resume payload."""

    @staticmethod
    def build_resume_payload(
        subtasks: Sequence[SubtaskRecord],
        *,
        existing_parent_files: dict[str, VFSRecord] | None = None,
    ) -> dict[str, Any]:
        """Build the structured payload passed to `Command(resume=...)` when parent resumes.

        When `existing_parent_files` is `None` (e.g. built at DB resume time before the
        parent LangGraph checkpoint is loaded), skip parent-version staleness comparison
        so pre-existing file edits are never misclassified as conflicts, and mark
        `delta_deferred=True` so `SubtaskDispatcher.dispatch_and_park()` merges deltas
        authoritatively against the live parent VFS snapshot upon resume.
        """
        delta_deferred = existing_parent_files is None
        deltas_input: list[tuple[str, dict[str, VFSRecord], dict[str, str] | None]] = []
        for st in subtasks:
            res = st.result if isinstance(st.result, dict) else {}
            delta = res.get("delta")
            if isinstance(delta, dict) and delta:
                base_versions = (
                    (st.input.get("base_versions") if isinstance(st.input, dict) else None)
                    if existing_parent_files is not None
                    else None
                )
                deltas_input.append((str(st.task_id), delta, base_versions))

        merged_delta, conflicts_by_task = (
            merge_worker_deltas(existing_parent_files, deltas_input)
            if deltas_input
            else ({}, {})
        )

        entries: list[dict[str, Any]] = []
        succeeded = 0
        failed = 0
        cancelled = 0

        for st in subtasks:
            tid = str(st.task_id)
            res = st.result if isinstance(st.result, dict) else {}
            if st.status == "success":
                succeeded += 1
            elif st.status == "error":
                failed += 1
            elif st.status == "cancelled":
                cancelled += 1

            tool_call_id = ""
            base_versions = None
            if isinstance(st.input, dict):
                tool_call_id = str(st.input.get("tool_call_id") or "")
                raw_bv = st.input.get("base_versions")
                if isinstance(raw_bv, dict):
                    base_versions = dict(raw_bv)

            raw_delta = res.get("delta") if isinstance(res.get("delta"), dict) else {}

            entry = {
                "task_id": tid,
                "batch_id": st.batch_id,
                "idempotency_key": st.idempotency_key,
                "tool_call_id": tool_call_id,
                "agent_type": st.agent_type,
                "status": st.status,
                "summary": str(res.get("summary") or st.error or f"Subtask {tid} ended with {st.status}."),
                "structured": res.get("structured"),
                "files_changed": list(res.get("files_changed") or []),
                "delta": dict(raw_delta),
                "base_versions": base_versions,
                "conflicts": list(conflicts_by_task.get(tid, [])),
                "error": st.error,
                "attempt": st.attempt,
            }
            entries.append(entry)

        return {
            "type": "subtasks_completed",
            "delta_deferred": delta_deferred,
            "total": len(subtasks),
            "succeeded": succeeded,
            "failed": failed,
            "cancelled": cancelled,
            "results": entries,
            "merged_delta": merged_delta,
            "conflicts_by_task": conflicts_by_task,
        }

    @staticmethod
    def build_resume_command(
        subtasks: Sequence[SubtaskRecord],
        *,
        existing_parent_files: dict[str, VFSRecord] | None = None,
    ) -> dict[str, Any]:
        """Wrap aggregated subtask results into a LangGraph `Command(resume=...)` dict."""
        return {
            "resume": SubtaskAggregator.build_resume_payload(
                subtasks,
                existing_parent_files=existing_parent_files,
            )
        }

    @staticmethod
    def format_entry_as_tool_content(entry: dict[str, Any]) -> str:
        """Format a single aggregated subtask entry into an orchestrator `ToolMessage` string."""
        conflicts = list(entry.get("conflicts") or [])
        if entry.get("structured") is not None and entry.get("status") == "success":
            payload: dict[str, Any] = dict(entry["structured"])
            if entry.get("files_changed"):
                payload.setdefault("_files_changed", entry["files_changed"])
            if conflicts:
                payload.setdefault("_conflicts", conflicts)
            return json.dumps(payload)

        header = (
            f"[subagent={entry.get('agent_type')} | task_id={entry.get('task_id')} "
            f"| status={entry.get('status')}]"
        )
        lines = [header, str(entry.get("summary") or "")]
        if entry.get("files_changed"):
            lines.append(f"Files changed: {', '.join(entry['files_changed'])}")
        if conflicts:
            lines.append("Conflicts: " + "; ".join(conflicts))
        err = entry.get("error")
        if err and str(err) not in str(entry.get("summary") or ""):
            lines.append(f"Error: {err}")
        return "\n".join(line for line in lines if line)
