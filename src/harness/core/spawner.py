"""Sub-agent parallel sync runner and background AsyncTaskManager runtime."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from harness.core.config import RunContext, extract_run_context
from harness.core.events import emit_custom_event
from harness.core.paths import (
    PathTraversalError,
    assert_no_path_collision,
    normalize_vfs_path,
)
from harness.core.settings import Settings
from harness.filesystem.base import VFSSession
from harness.state import (
    AsyncStatus,
    AsyncTaskRecord,
    HarnessState,
    SubTask,
    VFSRecord,
    WorkerResult,
    is_live_file,
    merge_files,
)
from harness.subagents.registry import (
    CompiledSubAgentSpec,
    RegisteredSubAgent,
    SubAgentRegistry,
    get_subagent_registry,
)
from harness.subagents.worker import (
    ModelResolver,
    build_compiled_subagent_input,
    build_worker_graph,
    build_worker_initial_input,
    extract_compiled_subagent_output,
    patch_dangling_tool_calls,
    run_worker_subtask,
)
from harness.tools.registry import ToolContext, ToolOutcome, ToolRegistry

TASK_TOOL_NAMES = frozenset({"task"})
TERMINAL_ASYNC_STATUSES: frozenset[AsyncStatus] = frozenset(
    {"success", "error", "timeout", "cancelled", "interrupted"}
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _validate_task_paths(
    raw_context_files: Any,
    raw_output_path: Any,
    *,
    work_dir: str,
) -> tuple[list[str], str]:
    """Validate and normalize `context_files` and `output_path` against VFS rules."""
    norm_ctx_files: list[str] = []
    if raw_context_files is None:
        raw_context_files = []
    if not isinstance(raw_context_files, list):
        raise PathTraversalError("context_files must be a list of VFS file paths.")
    for cf in raw_context_files:
        norm_ctx_files.append(normalize_vfs_path(str(cf), default_dir="/"))

    output_str = str(raw_output_path or "").strip()
    norm_output_path = ""
    if output_str:
        norm_output_path = normalize_vfs_path(output_str, default_dir=work_dir)
        if norm_output_path == "/todo.md":
            raise PathTraversalError("Sub-agents are forbidden from targeting /todo.md.")
    return norm_ctx_files, norm_output_path


def _snapshot_file_versions(files: dict[str, VFSRecord] | None) -> dict[str, str]:
    """Capture `updated_at` (or `deleted_at`) per path at task launch for conflict detection."""
    versions: dict[str, str] = {}
    if not files:
        return versions
    for path, rec in files.items():
        if is_live_file(rec):
            versions[path] = str(rec.get("updated_at") or "")
        else:
            versions[path] = f"deleted:{rec.get('deleted_at', '')}"
    return versions


def merge_worker_deltas(
    existing_files: dict[str, VFSRecord] | None,
    deltas_by_task: list[tuple[str, dict[str, VFSRecord], dict[str, str] | None]],
) -> tuple[dict[str, VFSRecord], dict[str, list[str]]]:
    """Merge worker VFS deltas safely with path-collision and conflict detection.

    `deltas_by_task` is a list of `(task_id, delta, base_versions)`.
    If `base_versions` is provided (async tasks) and the parent modified `path` after
    task launch, the parent's version is preserved and the worker's file is placed under
    `/work/<task_id>/conflicts/...` with a recorded conflict message.
    """
    current = merge_files(existing_files, None)
    live_paths: set[str] = {p for p, rec in current.items() if is_live_file(rec)}
    merged_delta: dict[str, VFSRecord] = {}
    path_writers: dict[str, str] = {}
    conflicts_by_task: dict[str, list[str]] = {}

    for task_id, delta, base_versions in deltas_by_task:
        for path, record in (delta or {}).items():
            target_path = path

            # Check async staleness conflict against parent modifications since launch
            if base_versions is not None:
                parent_rec = current.get(path)
                parent_ver: str | None = None
                if parent_rec is not None:
                    parent_ver = (
                        str(parent_rec.get("updated_at") or "")
                        if is_live_file(parent_rec)
                        else f"deleted:{parent_rec.get('deleted_at', '')}"
                    )
                launched_ver = base_versions.get(path)
                if parent_ver != launched_ver:
                    rel = path.lstrip("/")
                    conflict_path = f"/work/{task_id}/conflicts/{rel}"
                    conflicts_by_task.setdefault(task_id, []).append(
                        f"Path {path!r} changed in parent state while async task {task_id} was running; "
                        f"saved worker copy to {conflict_path!r} to preserve parent edits."
                    )
                    target_path = conflict_path

            try:
                if is_live_file(record):
                    assert_no_path_collision(target_path, live_paths)
            except PathTraversalError as exc:
                conflicts_by_task.setdefault(task_id, []).append(str(exc))
                continue

            if target_path in path_writers and path_writers[target_path] != task_id:
                prev_writer = path_writers[target_path]
                conflicts_by_task.setdefault(task_id, []).append(
                    f"Path {target_path!r} was modified by both {prev_writer} and {task_id}; "
                    f"{task_id} overwrote earlier changes."
                )

            path_writers[target_path] = task_id
            rec_copy: VFSRecord = dict(record)  # type: ignore[assignment]
            merged_delta[target_path] = rec_copy
            current[target_path] = rec_copy
            if is_live_file(rec_copy):
                live_paths.add(target_path)
            else:
                live_paths.discard(target_path)

    return merged_delta, conflicts_by_task


def _format_worker_result(
    result: WorkerResult,
    conflicts: list[str] | None = None,
) -> str:
    """Format a WorkerResult as the string content of its ToolMessage."""
    conflicts = conflicts or []
    if result.get("structured") is not None and result["status"] == "success":
        payload: dict[str, Any] = dict(result["structured"])  # type: ignore[arg-type]
        if result.get("files_changed"):
            payload.setdefault("_files_changed", result["files_changed"])
        if conflicts:
            payload.setdefault("_conflicts", conflicts)
        return json.dumps(payload)

    header = (
        f"[subagent={result['subagent_type']} | task_id={result['task_id']} "
        f"| status={result['status']}]"
    )
    lines = [header, result.get("summary") or ""]
    if result.get("files_changed"):
        lines.append(f"Files changed: {', '.join(result['files_changed'])}")
    if conflicts:
        lines.append("Conflicts: " + "; ".join(conflicts))
    if result.get("error") and result["error"] not in (result.get("summary") or ""):
        lines.append(f"Error: {result['error']}")
    return "\n".join(line for line in lines if line)


def _make_rejected_worker_result(
    *,
    task_id: str,
    tool_call_id: str,
    subagent_type: str,
    error: str,
) -> WorkerResult:
    emit_custom_event(
        "subagent_rejected",
        {"task_id": task_id, "subagent_type": subagent_type, "error": error},
    )
    return WorkerResult(
        task_id=task_id,
        tool_call_id=tool_call_id,
        subagent_type=subagent_type,
        status="rejected",
        summary=f"Rejected sub-agent task ({subagent_type}): {error}",
        structured=None,
        files_changed=[],
        delta={},
        error=error,
        duration_s=0.0,
    )


async def _run_single_sync_task(
    args: dict[str, Any],
    base_snapshot: dict[str, VFSRecord],
    *,
    tool_call_id: str,
    settings: Settings,
    registry: SubAgentRegistry,
    model_resolver: ModelResolver | Any = None,
    checkpointer: BaseCheckpointSaver | None = None,
    memory_manager: Any = None,
    mcp_manager: Any = None,
    run_ctx: RunContext | None = None,
) -> WorkerResult:
    """Validate and execute one synchronous `task` invocation."""
    task_id = f"sync_{uuid.uuid4().hex[:10]}"
    raw_type = args.get("subagent_type") or args.get("role") or "general-purpose"
    subagent_type = str(raw_type).strip()
    description = str(args.get("description") or "").strip()

    if registry.get(subagent_type) is None:
        available = ", ".join(registry.names())
        return _make_rejected_worker_result(
            task_id=task_id,
            tool_call_id=tool_call_id,
            subagent_type=subagent_type,
            error=f"Unknown subagent_type {subagent_type!r}. Available sub-agents: {available}.",
        )

    if not description:
        return _make_rejected_worker_result(
            task_id=task_id,
            tool_call_id=tool_call_id,
            subagent_type=subagent_type,
            error="Task description cannot be empty.",
        )

    try:
        norm_ctx_files, norm_output_path = _validate_task_paths(
            args.get("context_files"),
            args.get("output_path"),
            work_dir=f"/work/{task_id}",
        )
    except Exception as exc:
        return _make_rejected_worker_result(
            task_id=task_id,
            tool_call_id=tool_call_id,
            subagent_type=subagent_type,
            error=f"Invalid VFS path in task arguments: {exc}",
        )

    subtask = SubTask(
        task_id=task_id,
        tool_call_id=tool_call_id,
        subagent_type=subagent_type,
        description=description,
        context_files=norm_ctx_files,
        output_path=norm_output_path,
        base_files=merge_files(base_snapshot, None),
    )
    return await run_worker_subtask(
        subtask,
        settings=settings,
        subagent_registry=registry,
        model_resolver=model_resolver,
        checkpointer=checkpointer,
        memory_manager=memory_manager,
        mcp_manager=mcp_manager,
        run_ctx=run_ctx,
    )


async def execute_task_tool(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> ToolOutcome:
    """Executor for a single synchronous `task` tool call."""
    cfg = ctx.settings or Settings()
    reg = ctx.subagent_registry or get_subagent_registry()
    base_snapshot = await session.snapshot() if session is not None else merge_files(ctx.state_files, None)
    tc_id = ctx.tool_call_id or f"tc_{uuid.uuid4().hex[:8]}"

    result = await _run_single_sync_task(
        args,
        base_snapshot,
        tool_call_id=tc_id,
        settings=cfg,
        registry=reg,
        model_resolver=ctx.model_resolver,
        memory_manager=ctx.memory_manager,
        mcp_manager=ctx.mcp_manager,
        run_ctx=ctx.run_ctx,
    )
    merged_delta, conflicts_by_task = merge_worker_deltas(
        base_snapshot,
        [(result["task_id"], result.get("delta") or {}, None)],
    )
    content = _format_worker_result(result, conflicts_by_task.get(result["task_id"], []))
    update = {"files": merged_delta} if merged_delta else {}
    return ToolOutcome(content=content, state_update=update)


async def execute_orchestrator_tool_calls(
    tool_calls: list[dict[str, Any]],
    session: VFSSession,
    *,
    registry: ToolRegistry,
    ctx: ToolContext | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> tuple[list[ToolMessage], dict[str, Any]]:
    """Execute orchestrator tool calls for a turn, running multiple `task` calls in parallel.

    - Non-task calls (`fs`, `write_todos`, `start_async_task`, etc.) run first so any file
      edits made in the same turn are visible to sync `task` workers.
    - All `task` calls in the same turn run concurrently via `asyncio.gather` bounded by
      `settings.max_parallel_subagents`.
    - Returns `(tool_messages_in_original_order, merged_state_update)`.
    """
    base_ctx = ctx or ToolContext()
    cfg = base_ctx.settings or Settings()
    sub_reg = base_ctx.subagent_registry or get_subagent_registry()

    results_by_pos: dict[int, ToolMessage] = {}
    merged_files: dict[str, VFSRecord] = {}
    merged_async_tasks: dict[str, AsyncTaskRecord] = {}
    approved_calls: list[dict[str, Any]] = list(base_ctx.approved_calls or [])
    approved_calls_changed = False
    extra_updates: dict[str, Any] = {}

    non_task_calls: list[tuple[int, dict[str, Any]]] = []
    sync_task_calls: list[tuple[int, dict[str, Any]]] = []

    for pos, tc in enumerate(tool_calls):
        if tc.get("name") in TASK_TOOL_NAMES:
            sync_task_calls.append((pos, tc))
        else:
            non_task_calls.append((pos, tc))

    # 1a. Pre-flight HITL authorization for MCP tools BEFORE executing any side-effecting tool
    #     in this turn. Because LangGraph replays the entire node on `interrupt()` resume,
    #     resolving all HITL prompts first guarantees earlier tools in the same turn never run twice.
    preauthorized_hitl: dict[str, Any] = {}
    if base_ctx.mcp_manager is not None and non_task_calls:
        preflight_approved = list(approved_calls)
        conns_map = getattr(base_ctx.mcp_manager, "_connections", {})
        for pos, tc in non_task_calls:
            tc_name = str(tc.get("name", ""))
            tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
            tc_id = str(tc.get("id") or f"tc_{pos}")
            binding = registry.get(tc_name)
            if binding is None or binding.source != "mcp" or not binding.server_name:
                continue
            conn = conns_map.get(binding.server_name)
            if conn is None or not conn.config.enabled or conn.state in ("disabled", "closed"):
                continue
            # Only pre-authorize if ACL and circuit breaker would permit execution
            allowed, _ = conn._access_controller.check_access(
                agent_name=base_ctx.agent_name or "orchestrator",
                server_name=conn.name,
                registered_tool_name=binding.name,
                upstream_tool_name=binding.upstream_name or binding.name,
                annotations=binding.mcp_annotations,
            )
            if not allowed or not conn.circuit.allow_request():
                continue
            gate_res = await conn._hitl_gate.authorize(
                server_name=conn.name,
                tool_name=binding.name,
                upstream_tool_name=binding.upstream_name or binding.name,
                args=dict(tc_args),
                annotations=binding.mcp_annotations,
                agent_name=base_ctx.agent_name or "orchestrator",
                approved_calls=preflight_approved,
                server_hitl_mode=conn.config.hitl_mode,
                server_require_patterns=conn.config.require_approval_tools,
                server_auto_approve_patterns=conn.config.auto_approve_tools,
            )
            preauthorized_hitl[tc_id] = gate_res
            if gate_res.approved_call_record is not None:
                preflight_approved.append(gate_res.approved_call_record)

    # 1b. Execute non-task calls first (preserving turn ordering)
    for pos, tc in non_task_calls:
        tc_name = str(tc.get("name", ""))
        tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
        tc_id = str(tc.get("id") or f"tc_{pos}")
        call_ctx = ToolContext(
            run_ctx=base_ctx.run_ctx,
            state_files=merge_files(base_ctx.state_files, merged_files),
            async_tasks={**(base_ctx.async_tasks or {}), **merged_async_tasks},
            approved_calls=list(approved_calls),
            settings=cfg,
            subagent_registry=sub_reg,
            task_manager=base_ctx.task_manager,
            memory_manager=base_ctx.memory_manager,
            mcp_manager=base_ctx.mcp_manager,
            model_resolver=base_ctx.model_resolver,
            subtask_dispatcher=base_ctx.subtask_dispatcher,
            parent_run_id=base_ctx.parent_run_id,
            tool_call_id=tc_id,
            agent_name=base_ctx.agent_name,
            preauthorized_hitl=preauthorized_hitl,
        )
        try:
            outcome = await registry.execute_outcome(
                tc_name,
                tc_args,
                session,
                ctx=call_ctx,
                for_worker=False,
            )
            for k, v in outcome.state_update.items():
                if k == "files" and isinstance(v, dict):
                    merged_files = merge_files(merged_files, v)
                elif k == "async_tasks" and isinstance(v, dict):
                    merged_async_tasks.update(v)
                elif k == "approved_calls" and isinstance(v, list):
                    approved_calls = list(v)
                    approved_calls_changed = True
                else:
                    extra_updates[k] = v
            results_by_pos[pos] = outcome.to_tool_message(tool_call_id=tc_id, name=tc_name)
        except GraphInterrupt:
            raise
        except Exception as exc:
            msg_text = f"Error executing {tc_name}: {type(exc).__name__}: {exc}"
            results_by_pos[pos] = ToolMessage(
                content=msg_text,
                tool_call_id=tc_id,
                name=tc_name,
                status="error",
            )

    # 2. Execute `task` calls either via Durable Async Sub-Agent Orchestration (in QueueWorker)
    #    or concurrently via in-process asyncio.gather (standalone OrchestratorAgent).
    if sync_task_calls:
        session_view = await session.snapshot()
        base_snapshot = merge_files(session_view, merged_files)

        if base_ctx.subtask_dispatcher is not None and base_ctx.parent_run_id:
            from harness.agent_server.orchestration.aggregator import SubtaskAggregator
            from harness.agent_server.subtasks.models import (
                DAGCycleError,
                SubtaskSpecInput,
                compute_subtask_idempotency_key,
            )

            parent_thread_id = (
                base_ctx.run_ctx.thread_id
                if base_ctx.run_ctx is not None
                else "default_thread"
            )
            parent_user_id = (
                base_ctx.run_ctx.user_id
                if base_ctx.run_ctx is not None
                else "default_user"
            )
            base_versions = _snapshot_file_versions(base_snapshot)

            valid_specs: list[SubtaskSpecInput] = []
            dispatched_meta: list[tuple[int, str, str, str]] = []

            for pos, tc in sync_task_calls:
                tc_name = str(tc.get("name", "task"))
                tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                tc_id = str(tc.get("id") or f"tc_{pos}")
                raw_type = tc_args.get("subagent_type") or tc_args.get("role") or "general-purpose"
                subagent_type = str(raw_type).strip()
                description = str(tc_args.get("description") or "").strip()

                if sub_reg.get(subagent_type) is None:
                    available = ", ".join(sub_reg.names())
                    rej = _make_rejected_worker_result(
                        task_id=f"rejected_{tc_id}",
                        tool_call_id=tc_id,
                        subagent_type=subagent_type,
                        error=f"Unknown subagent_type {subagent_type!r}. Available sub-agents: {available}.",
                    )
                    results_by_pos[pos] = ToolMessage(
                        content=_format_worker_result(rej),
                        tool_call_id=tc_id,
                        name=tc_name,
                        status="error",
                    )
                    continue

                if not description:
                    rej = _make_rejected_worker_result(
                        task_id=f"rejected_{tc_id}",
                        tool_call_id=tc_id,
                        subagent_type=subagent_type,
                        error="Task description cannot be empty.",
                    )
                    results_by_pos[pos] = ToolMessage(
                        content=_format_worker_result(rej),
                        tool_call_id=tc_id,
                        name=tc_name,
                        status="error",
                    )
                    continue

                try:
                    norm_ctx_files, norm_output_path = _validate_task_paths(
                        tc_args.get("context_files"),
                        tc_args.get("output_path"),
                        work_dir=f"/work/{tc_id}",
                    )
                except Exception as exc:
                    rej = _make_rejected_worker_result(
                        task_id=f"rejected_{tc_id}",
                        tool_call_id=tc_id,
                        subagent_type=subagent_type,
                        error=f"Invalid VFS path in task arguments: {exc}",
                    )
                    results_by_pos[pos] = ToolMessage(
                        content=_format_worker_result(rej),
                        tool_call_id=tc_id,
                        name=tc_name,
                        status="error",
                    )
                    continue

                raw_deps = tc_args.get("depends_on")
                if raw_deps is None:
                    norm_deps: list[str] = []
                elif isinstance(raw_deps, list):
                    norm_deps = [str(d).strip() for d in raw_deps if str(d).strip()]
                else:
                    rej = _make_rejected_worker_result(
                        task_id=f"rejected_{tc_id}",
                        tool_call_id=tc_id,
                        subagent_type=subagent_type,
                        error="depends_on must be a list of sibling idempotency_key or task_id strings.",
                    )
                    results_by_pos[pos] = ToolMessage(
                        content=_format_worker_result(rej),
                        tool_call_id=tc_id,
                        name=tc_name,
                        status="error",
                    )
                    continue

                explicit_key = str(tc_args.get("idempotency_key") or "").strip() or None
                stable_key = compute_subtask_idempotency_key(
                    agent_type=subagent_type,
                    input_data={
                        "description": description,
                        "context_files": norm_ctx_files,
                        "output_path": norm_output_path,
                        "depends_on": norm_deps,
                    },
                    tool_call_id=tc_id,
                    explicit_key=explicit_key,
                )

                spec_input = SubtaskSpecInput(
                    agent_type=subagent_type,
                    idempotency_key=stable_key,
                    depends_on=norm_deps,
                    tool_call_id=tc_id,
                    input={
                        "description": description,
                        "context_files": norm_ctx_files,
                        "output_path": norm_output_path,
                        "tool_call_id": tc_id,
                        "user_id": parent_user_id,
                        "base_files": merge_files(base_snapshot, None),
                        "base_versions": base_versions,
                    },
                )
                valid_specs.append(spec_input)
                dispatched_meta.append((pos, tc_id, tc_name, stable_key))

            if valid_specs:
                try:
                    aggregated = await base_ctx.subtask_dispatcher.dispatch_and_park(
                        parent_run_id=base_ctx.parent_run_id,
                        parent_thread_id=parent_thread_id,
                        specs=valid_specs,
                        base_files=base_snapshot,
                    )
                except GraphInterrupt:
                    raise
                except DAGCycleError as exc:
                    for pos, tc_id, tc_name, _ in dispatched_meta:
                        results_by_pos[pos] = ToolMessage(
                            content=f"Invalid subtask dependency DAG: {exc}",
                            tool_call_id=tc_id,
                            name=tc_name,
                            status="error",
                        )
                else:
                    batch_delta = aggregated.get("merged_delta")
                    if isinstance(batch_delta, dict) and batch_delta:
                        merged_files = merge_files(merged_files, batch_delta)

                    entries = list(aggregated.get("results") or [])
                    by_tc_id: dict[str, dict[str, Any]] = {}
                    by_ikey: dict[str, dict[str, Any]] = {}
                    for entry in entries:
                        if not isinstance(entry, dict):
                            continue
                        etid = str(entry.get("tool_call_id") or "")
                        eikey = str(entry.get("idempotency_key") or "")
                        if etid:
                            by_tc_id[etid] = entry
                        if eikey:
                            by_ikey[eikey] = entry

                    for pos, tc_id, tc_name, stable_key in dispatched_meta:
                        entry = by_tc_id.get(tc_id) or by_ikey.get(stable_key)
                        if entry is None:
                            results_by_pos[pos] = ToolMessage(
                                content=f"Subtask result missing for tool_call_id={tc_id} ({stable_key}).",
                                tool_call_id=tc_id,
                                name=tc_name,
                                status="error",
                            )
                        else:
                            formatted = SubtaskAggregator.format_entry_as_tool_content(entry)
                            msg_status = "error" if entry.get("status") in ("error", "cancelled") else "success"
                            results_by_pos[pos] = ToolMessage(
                                content=formatted,
                                tool_call_id=tc_id,
                                name=tc_name,
                                status=msg_status,
                            )
        else:
            has_any_deps = any(
                isinstance(tc.get("args"), dict) and bool(tc["args"].get("depends_on"))
                for _, tc in sync_task_calls
            )
            sem = asyncio.Semaphore(cfg.max_parallel_subagents)

            async def _bounded_run(
                pos: int,
                tc: dict[str, Any],
                wave_base: dict[str, VFSRecord],
            ) -> tuple[int, str, WorkerResult]:
                tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                tc_id = str(tc.get("id") or f"tc_{pos}")
                async with sem:
                    res = await _run_single_sync_task(
                        tc_args,
                        wave_base,
                        tool_call_id=tc_id,
                        settings=cfg,
                        registry=sub_reg,
                        model_resolver=base_ctx.model_resolver,
                        checkpointer=checkpointer,
                        memory_manager=base_ctx.memory_manager,
                        mcp_manager=base_ctx.mcp_manager,
                        run_ctx=base_ctx.run_ctx,
                    )
                return pos, tc_id, res

            if not has_any_deps:
                gathered = await asyncio.gather(
                    *(_bounded_run(pos, tc, base_snapshot) for pos, tc in sync_task_calls)
                )

                deltas_input = [
                    (res["task_id"], res.get("delta") or {}, None) for _, _, res in gathered
                ]
                batch_delta, conflicts_by_task = merge_worker_deltas(base_snapshot, deltas_input)
                merged_files = merge_files(merged_files, batch_delta)

                for pos, tc_id, res in gathered:
                    formatted = _format_worker_result(res, conflicts_by_task.get(res["task_id"], []))
                    results_by_pos[pos] = ToolMessage(
                        content=formatted,
                        tool_call_id=tc_id,
                        status="error" if res["status"] in ("failed", "timeout", "rejected") else "success",
                    )
            else:
                # Standalone DAG topological wave execution honoring `depends_on`
                from harness.agent_server.orchestration.dependency import validate_subtask_dag
                from harness.agent_server.subtasks.models import DAGCycleError, SubtaskSpecInput

                spec_list: list[SubtaskSpecInput] = []
                key_to_call: dict[str, tuple[int, dict[str, Any], list[str]]] = {}
                for pos, tc in sync_task_calls:
                    tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                    tc_id = str(tc.get("id") or f"tc_{pos}")
                    key = str(tc_args.get("idempotency_key") or tc_id).strip()
                    raw_deps = tc_args.get("depends_on") or []
                    deps = [str(d).strip() for d in raw_deps if str(d).strip()] if isinstance(raw_deps, list) else []
                    atype = str(tc_args.get("subagent_type") or tc_args.get("role") or "general-purpose").strip()
                    spec_list.append(
                        SubtaskSpecInput(
                            agent_type=atype,
                            idempotency_key=key,
                            depends_on=deps,
                            tool_call_id=tc_id,
                        )
                    )
                    key_to_call[key] = (pos, tc, deps)

                try:
                    validate_subtask_dag(spec_list)
                except DAGCycleError as exc:
                    for pos, tc in sync_task_calls:
                        tc_id = str(tc.get("id") or f"tc_{pos}")
                        results_by_pos[pos] = ToolMessage(
                            content=f"Invalid subtask dependency DAG: {exc}",
                            tool_call_id=tc_id,
                            status="error",
                        )
                else:
                    completed_status: dict[str, str] = {}
                    remaining = set(key_to_call.keys())
                    wave_snapshot = merge_files(base_snapshot, None)

                    while remaining:
                        # Cascade upstream failures first
                        failed_keys = [
                            k
                            for k in list(remaining)
                            if any(
                                completed_status.get(dep) in ("failed", "timeout", "rejected", "cancelled")
                                for dep in key_to_call[k][2]
                            )
                        ]
                        for fk in failed_keys:
                            remaining.remove(fk)
                            pos, tc, deps = key_to_call[fk]
                            tc_id = str(tc.get("id") or f"tc_{pos}")
                            completed_status[fk] = "cancelled"
                            results_by_pos[pos] = ToolMessage(
                                content=f"Skipped subtask {fk!r} because upstream dependency failed ({deps}).",
                                tool_call_id=tc_id,
                                status="error",
                            )
                        if not remaining:
                            break

                        ready_keys = [
                            k
                            for k in remaining
                            if all(completed_status.get(dep) == "success" for dep in key_to_call[k][2])
                        ]
                        if not ready_keys:
                            # Defensive guard against unexpected stall
                            for rk in list(remaining):
                                remaining.remove(rk)
                                pos, tc, _ = key_to_call[rk]
                                tc_id = str(tc.get("id") or f"tc_{pos}")
                                results_by_pos[pos] = ToolMessage(
                                    content=f"Subtask {rk!r} could not be scheduled due to unsatisfied dependencies.",
                                    tool_call_id=tc_id,
                                    status="error",
                                )
                            break

                        wave_gathered = await asyncio.gather(
                            *(
                                _bounded_run(key_to_call[k][0], key_to_call[k][1], wave_snapshot)
                                for k in ready_keys
                            )
                        )
                        deltas_in = [
                            (res["task_id"], res.get("delta") or {}, None)
                            for _, _, res in wave_gathered
                        ]
                        w_delta, w_conflicts = merge_worker_deltas(wave_snapshot, deltas_in)
                        wave_snapshot = merge_files(wave_snapshot, w_delta)
                        merged_files = merge_files(merged_files, w_delta)

                        for k, (pos, tc_id, res) in zip(ready_keys, wave_gathered, strict=True):
                            remaining.remove(k)
                            completed_status[k] = res["status"]
                            formatted = _format_worker_result(res, w_conflicts.get(res["task_id"], []))
                            results_by_pos[pos] = ToolMessage(
                                content=formatted,
                                tool_call_id=tc_id,
                                status="error" if res["status"] in ("failed", "timeout", "rejected") else "success",
                            )

    # Include any session.delta created by fs/planning tools during this turn
    session_delta = session.delta
    if session_delta:
        merged_files = merge_files(session_delta, merged_files)

    ordered_messages = [results_by_pos[i] for i in range(len(tool_calls))]
    state_update: dict[str, Any] = {**extra_updates}
    if merged_files:
        state_update["files"] = merged_files
    if merged_async_tasks:
        state_update["async_tasks"] = merged_async_tasks
    if approved_calls_changed:
        state_update["approved_calls"] = approved_calls

    return ordered_messages, state_update


# ---------------------------------------------------------------------------
# Async Background Sub-Agent Runtime (TaskStore + AsyncTaskManager)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class StoredTaskEntry:
    """Internal entry held in TaskStore combining metadata and accumulated worker VFS delta."""

    parent_thread_id: str
    record: AsyncTaskRecord
    delta: dict[str, VFSRecord] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)


class TaskStore(Protocol):
    """Persistence interface for background async sub-agent metadata and deltas."""

    async def put(
        self,
        parent_thread_id: str,
        record: AsyncTaskRecord,
        *,
        delta: dict[str, VFSRecord] | None = None,
        conflicts: list[str] | None = None,
    ) -> None:
        ...

    async def get(self, task_id: str) -> StoredTaskEntry | None:
        ...

    async def list_for_parent(
        self,
        parent_thread_id: str | None = None,
    ) -> list[StoredTaskEntry]:
        ...


class BaseStoreTaskStore:
    """Persistent TaskStore backed directly by LangGraph BaseStore (e.g. AsyncPostgresStore).

    Stores every task under `("async_tasks", parent_thread_id)` plus a lookup index
    under `("async_tasks_index",)` so `get(task_id)` works across application restarts.
    """

    _INDEX_NS = ("async_tasks_index",)

    def __init__(self, store: BaseStore) -> None:
        self._store = store

    async def put(
        self,
        parent_thread_id: str,
        record: AsyncTaskRecord,
        *,
        delta: dict[str, VFSRecord] | None = None,
        conflicts: list[str] | None = None,
    ) -> None:
        task_id = record["task_id"]
        existing = await self.get(task_id)
        resolved_delta = (
            merge_files(delta, None)
            if delta is not None
            else (merge_files(existing.delta, None) if existing else {})
        )
        resolved_conflicts = (
            list(conflicts)
            if conflicts is not None
            else (list(existing.conflicts) if existing else [])
        )
        payload = {
            "parent_thread_id": parent_thread_id,
            "record": dict(record),
            "delta": dict(resolved_delta),
            "conflicts": list(resolved_conflicts),
        }
        ns = ("async_tasks", parent_thread_id)
        await self._store.aput(ns, task_id, payload, index=False)
        await self._store.aput(
            self._INDEX_NS,
            task_id,
            {"parent_thread_id": parent_thread_id},
            index=False,
        )

    async def get(self, task_id: str) -> StoredTaskEntry | None:
        idx_item = await self._store.aget(self._INDEX_NS, task_id)
        if idx_item is None or not isinstance(idx_item.value, dict):
            return None
        parent_thread_id = str(idx_item.value.get("parent_thread_id") or "")
        if not parent_thread_id:
            return None
        item = await self._store.aget(("async_tasks", parent_thread_id), task_id)
        if item is None or not isinstance(item.value, dict):
            return None
        val = item.value
        return StoredTaskEntry(
            parent_thread_id=parent_thread_id,
            record=dict(val.get("record") or {}),  # type: ignore[arg-type]
            delta=merge_files(val.get("delta"), None),
            conflicts=list(val.get("conflicts") or []),
        )

    async def list_for_parent(
        self,
        parent_thread_id: str | None = None,
    ) -> list[StoredTaskEntry]:
        entries: list[StoredTaskEntry] = []
        if parent_thread_id is not None:
            raw_items = await self._store.asearch(("async_tasks", parent_thread_id), limit=500)
            for item in raw_items:
                if not isinstance(item.value, dict):
                    continue
                val = item.value
                entries.append(
                    StoredTaskEntry(
                        parent_thread_id=str(val.get("parent_thread_id") or parent_thread_id),
                        record=dict(val.get("record") or {}),  # type: ignore[arg-type]
                        delta=merge_files(val.get("delta"), None),
                        conflicts=list(val.get("conflicts") or []),
                    )
                )
        else:
            idx_items = await self._store.asearch(self._INDEX_NS, limit=500)
            for idx_item in idx_items:
                found = await self.get(idx_item.key)
                if found is not None:
                    entries.append(found)
        entries.sort(key=lambda e: str(e.record.get("created_at") or ""))
        return entries


class InMemoryTaskStore:
    """In-memory TaskStore with optional write-through to a LangGraph BaseStore."""

    def __init__(self, langgraph_store: BaseStore | None = None) -> None:
        self._entries: dict[str, StoredTaskEntry] = {}
        self._lg_store = langgraph_store

    async def put(
        self,
        parent_thread_id: str,
        record: AsyncTaskRecord,
        *,
        delta: dict[str, VFSRecord] | None = None,
        conflicts: list[str] | None = None,
    ) -> None:
        task_id = record["task_id"]
        existing = self._entries.get(task_id)
        resolved_delta = (
            merge_files(delta, None)
            if delta is not None
            else (merge_files(existing.delta, None) if existing else {})
        )
        resolved_conflicts = (
            list(conflicts)
            if conflicts is not None
            else (list(existing.conflicts) if existing else [])
        )
        entry = StoredTaskEntry(
            parent_thread_id=parent_thread_id,
            record=dict(record),  # type: ignore[arg-type]
            delta=resolved_delta,
            conflicts=resolved_conflicts,
        )
        self._entries[task_id] = entry

        if self._lg_store is not None:
            ns = ("async_tasks", parent_thread_id)
            payload = {
                "parent_thread_id": parent_thread_id,
                "record": dict(entry.record),
                "delta": dict(entry.delta),
                "conflicts": list(entry.conflicts),
            }
            if hasattr(self._lg_store, "aput"):
                await self._lg_store.aput(ns, task_id, payload)
            else:
                self._lg_store.put(ns, task_id, payload)

    async def get(self, task_id: str) -> StoredTaskEntry | None:
        entry = self._entries.get(task_id)
        if entry is None:
            return None
        return StoredTaskEntry(
            parent_thread_id=entry.parent_thread_id,
            record=dict(entry.record),  # type: ignore[arg-type]
            delta=merge_files(entry.delta, None),
            conflicts=list(entry.conflicts),
        )

    async def list_for_parent(
        self,
        parent_thread_id: str | None = None,
    ) -> list[StoredTaskEntry]:
        items: list[StoredTaskEntry] = []
        for entry in self._entries.values():
            if parent_thread_id is not None and entry.parent_thread_id != parent_thread_id:
                continue
            items.append(
                StoredTaskEntry(
                    parent_thread_id=entry.parent_thread_id,
                    record=dict(entry.record),  # type: ignore[arg-type]
                    delta=merge_files(entry.delta, None),
                    conflicts=list(entry.conflicts),
                )
            )
        items.sort(key=lambda e: e.record["created_at"])
        return items


class AsyncTaskManager:
    """Manages non-blocking background sub-agents on checkpointed LangGraph threads."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        subagent_registry: SubAgentRegistry | None = None,
        model_resolver: ModelResolver | Any = None,
        checkpointer: BaseCheckpointSaver | None = None,
        store: TaskStore | None = None,
        langgraph_store: BaseStore | None = None,
        memory_manager: Any = None,
        mcp_manager: Any = None,
    ) -> None:
        self._settings = settings or Settings()
        self._registry = subagent_registry or get_subagent_registry()
        self._model_resolver = model_resolver
        self._checkpointer = checkpointer if checkpointer is not None else MemorySaver()
        self._memory_manager = memory_manager
        self._mcp_manager = mcp_manager
        if store is not None:
            self._store: TaskStore = store
        elif langgraph_store is not None:
            self._store = BaseStoreTaskStore(langgraph_store)
        else:
            self._store = InMemoryTaskStore()
        self._worker_graph: CompiledStateGraph = build_worker_graph(
            settings=self._settings,
            subagent_registry=self._registry,
            model_resolver=self._model_resolver,
            checkpointer=self._checkpointer,
            memory_manager=self._memory_manager,
            mcp_manager=self._mcp_manager,
            emit_events=True,
        )
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._task_run_ctxs: dict[str, RunContext] = {}
        self._queued_followups: dict[str, deque[str]] = {}
        self._cancelling: set[str] = set()
        self._interrupting: set[str] = set()
        self._locks: dict[str, asyncio.Lock] = {}

    def _lock_for(self, task_id: str) -> asyncio.Lock:
        lock = self._locks.get(task_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[task_id] = lock
        return lock

    async def start(
        self,
        *,
        parent_thread_id: str,
        subagent_type: str,
        description: str,
        context_files: list[str] | None = None,
        output_path: str = "",
        base_files: dict[str, VFSRecord] | None = None,
        run_ctx: RunContext | None = None,
    ) -> AsyncTaskRecord:
        """Launch a new background sub-agent on its own thread and return immediately."""
        spec = self._registry.get(subagent_type)
        if spec is None:
            available = ", ".join(self._registry.names())
            raise ValueError(
                f"Unknown subagent_type {subagent_type!r}. Available sub-agents: {available}."
            )
        if not spec.async_enabled:
            raise PermissionError(
                f"Sub-agent {subagent_type!r} is disabled for async background execution."
            )
        if not description or not description.strip():
            raise ValueError("Task description cannot be empty.")

        existing = await self._store.list_for_parent(parent_thread_id)
        active_count = sum(
            1 for e in existing if e.record["status"] in ("pending", "running")
        )
        if active_count >= self._settings.max_concurrent_async_tasks:
            raise RuntimeError(
                f"Reached max_concurrent_async_tasks limit ({self._settings.max_concurrent_async_tasks}) "
                f"for thread {parent_thread_id!r}. Wait for or cancel an active task first."
            )

        task_id = f"atask_{uuid.uuid4().hex[:12]}"
        norm_ctx_files, norm_output_path = _validate_task_paths(
            context_files or [],
            output_path,
            work_dir=f"/work/{task_id}",
        )
        snapshot = merge_files(base_files, None)
        base_versions = _snapshot_file_versions(snapshot)
        now = _utc_now_iso()

        record = AsyncTaskRecord(
            task_id=task_id,
            subagent_type=subagent_type,
            description=description.strip(),
            status="running",
            steps=0,
            last_action="launched",
            created_at=now,
            last_checked_at=None,
            last_updated_at=now,
            base_versions=base_versions,
            result_summary=None,
            structured=None,
            error=None,
            files_changed=[],
            delivered=False,
        )
        await self._store.put(parent_thread_id, record, delta={})

        subtask = SubTask(
            task_id=task_id,
            tool_call_id=task_id,
            subagent_type=subagent_type,
            description=description.strip(),
            context_files=norm_ctx_files,
            output_path=norm_output_path,
            base_files=snapshot,
        )
        if isinstance(spec, CompiledSubAgentSpec):
            max_steps = self._settings.worker_recursion_limit
            initial_input = await build_compiled_subagent_input(spec, subtask)
        else:
            max_steps = spec.max_steps or self._settings.worker_recursion_limit
            initial_input = await build_worker_initial_input(subtask, max_steps=max_steps)

        if run_ctx is not None:
            self._task_run_ctxs[task_id] = run_ctx

        self._spawn_worker_coro(
            task_id=task_id,
            parent_thread_id=parent_thread_id,
            graph_input=initial_input,
            max_steps=max_steps,
        )

        emit_custom_event(
            "async_task_started",
            {
                "task_id": task_id,
                "parent_thread_id": parent_thread_id,
                "subagent_type": subagent_type,
            },
        )
        return dict(record)  # type: ignore[return-value]

    def _spawn_worker_coro(
        self,
        *,
        task_id: str,
        parent_thread_id: str,
        graph_input: dict[str, Any],
        max_steps: int,
    ) -> asyncio.Task[Any]:
        bg_task = asyncio.create_task(
            self._run_worker_loop(
                task_id=task_id,
                parent_thread_id=parent_thread_id,
                initial_input=graph_input,
                max_steps=max_steps,
            ),
            name=f"harness_async_{task_id}",
        )
        self._active_tasks[task_id] = bg_task
        return bg_task

    def _resolve_target_graph(self, spec: RegisteredSubAgent) -> Any:
        if isinstance(spec, CompiledSubAgentSpec):
            return spec.runnable
        return self._worker_graph

    async def _safe_get_state_values(self, target_graph: Any, run_cfg: dict[str, Any]) -> dict[str, Any]:
        """Read checkpointed state values if `target_graph` supports checkpointing."""
        if not hasattr(target_graph, "aget_state"):
            return {}
        if getattr(target_graph, "checkpointer", None) is None:
            return {}
        try:
            snap = await target_graph.aget_state(run_cfg)
            return dict(snap.values) if snap and isinstance(snap.values, dict) else {}
        except Exception:
            return {}

    def _build_followup_input(
        self,
        spec: RegisteredSubAgent,
        message: str,
        *,
        prior_vals: dict[str, Any],
        max_steps: int,
    ) -> dict[str, Any]:
        """Build graph input for follow-up instructions (interrupt or enqueue)."""
        prior_msgs = list(prior_vals.get("messages") or [])
        repaired = patch_dangling_tool_calls(prior_msgs)
        extra_tool_msgs = [
            m for m in repaired[len(prior_msgs):] if isinstance(m, ToolMessage)
        ]
        if isinstance(spec, CompiledSubAgentSpec):
            if spec.followup_mapper is not None:
                return dict(spec.followup_mapper(message, prior_vals))
            return {
                "messages": [*extra_tool_msgs, HumanMessage(content=message)],
            }
        return {
            "messages": [*extra_tool_msgs, HumanMessage(content=message)],
            "steps": 0,
            "max_steps": max_steps,
        }

    async def _run_worker_loop(
        self,
        *,
        task_id: str,
        parent_thread_id: str,
        initial_input: dict[str, Any],
        max_steps: int,
    ) -> None:
        cfg_meta: dict[str, Any] = {"thread_id": task_id}
        task_rctx = self._task_run_ctxs.get(task_id)
        if task_rctx is not None:
            cfg_meta["user_id"] = task_rctx.user_id
        run_cfg = {
            "configurable": cfg_meta,
            "recursion_limit": max(25, max_steps * 3 + 5),
        }
        current_input: dict[str, Any] | None = initial_input

        while current_input is not None:
            entry = await self._store.get(task_id)
            if entry is None:
                return
            rec = entry.record
            spec = self._registry.require(rec["subagent_type"])
            target_graph = self._resolve_target_graph(spec)
            is_compiled = isinstance(spec, CompiledSubAgentSpec)
            delta_acc = merge_files(entry.delta, None)
            merged_state_acc: dict[str, Any] = {}

            try:
                async def _stream_run() -> None:
                    nonlocal delta_acc, merged_state_acc
                    if hasattr(target_graph, "astream"):
                        try:
                            async for chunk in target_graph.astream(
                                current_input,
                                config=run_cfg,
                                stream_mode="updates",
                            ):
                                if not isinstance(chunk, dict):
                                    continue
                                for node_name, node_out in chunk.items():
                                    if not isinstance(node_out, dict):
                                        continue
                                    merged_state_acc.update(node_out)
                                    if "delta" in node_out and isinstance(node_out["delta"], dict):
                                        delta_acc = merge_files(delta_acc, node_out["delta"])
                                        rec["files_changed"] = sorted(delta_acc.keys())
                                    if "steps" in node_out:
                                        rec["steps"] = int(node_out["steps"])
                                    elif is_compiled:
                                        rec["steps"] = int(rec.get("steps") or 0) + 1
                                    if "last_action" in node_out:
                                        rec["last_action"] = str(node_out["last_action"])
                                    elif is_compiled:
                                        rec["last_action"] = f"completed node: {node_name}"
                                    if "final_summary" in node_out:
                                        rec["result_summary"] = str(node_out["final_summary"])
                                    elif "final_answer" in node_out and node_out["final_answer"]:
                                        rec["result_summary"] = str(node_out["final_answer"])
                                    if "structured" in node_out:
                                        rec["structured"] = node_out["structured"]
                                    rec["last_updated_at"] = _utc_now_iso()
                                    await self._store.put(parent_thread_id, rec, delta=delta_acc)
                            return
                        except TypeError:
                            # Runnable without LangGraph stream_mode="updates" support: fall back to ainvoke
                            pass

                    if hasattr(target_graph, "ainvoke"):
                        out = await target_graph.ainvoke(current_input, config=run_cfg)
                    else:
                        out = await asyncio.to_thread(target_graph.invoke, current_input, run_cfg)
                    if isinstance(out, dict):
                        merged_state_acc.update(out)
                    else:
                        merged_state_acc["final_summary"] = str(out)

                await asyncio.wait_for(_stream_run(), timeout=self._settings.async_task_timeout_s)

                # Read authoritative checkpointed state on completion if available
                vals = await self._safe_get_state_values(target_graph, run_cfg)
                combined_vals = {**merged_state_acc, **vals}

                # Check if sub-agent paused on a LangGraph `interrupt()` (HITL / elicitation)
                pending_interrupts: list[Any] = []
                if isinstance(combined_vals.get("__interrupt__"), (list, tuple)):
                    pending_interrupts.extend(
                        getattr(it, "value", it) for it in combined_vals["__interrupt__"]
                    )
                elif hasattr(target_graph, "aget_state") and getattr(target_graph, "checkpointer", None) is not None:
                    try:
                        snap = await target_graph.aget_state(run_cfg)
                        for it in getattr(snap, "interrupts", None) or ():
                            pending_interrupts.append(getattr(it, "value", it))
                    except Exception:
                        pass

                if pending_interrupts:
                    delta_acc = merge_files(delta_acc, combined_vals.get("delta"))
                    rec["files_changed"] = sorted(delta_acc.keys())
                    rec["status"] = "waiting"
                    rec["last_action"] = "waiting for human input/approval"
                    rec["structured"] = {"interrupts": pending_interrupts}
                    rec["last_updated_at"] = _utc_now_iso()
                    await self._store.put(parent_thread_id, rec, delta=delta_acc)
                    emit_custom_event(
                        "async_task_interrupted",
                        {
                            "task_id": task_id,
                            "parent_thread_id": parent_thread_id,
                            "interrupts": pending_interrupts,
                        },
                    )
                    return

                if isinstance(spec, CompiledSubAgentSpec):
                    summary, structured, extracted_delta = extract_compiled_subagent_output(
                        spec, combined_vals
                    )
                    delta_acc = merge_files(delta_acc, extracted_delta)
                    rec["files_changed"] = sorted(delta_acc.keys())
                    rec["result_summary"] = summary
                    if structured is not None:
                        rec["structured"] = structured
                    if combined_vals.get("status") == "error":
                        rec["status"] = "error"
                        rec["error"] = str(combined_vals.get("execution_error") or summary)
                        rec["last_action"] = "failed"
                        rec["last_updated_at"] = _utc_now_iso()
                        await self._store.put(parent_thread_id, rec, delta=delta_acc)
                        return
                else:
                    delta_acc = merge_files(delta_acc, combined_vals.get("delta"))
                    rec["files_changed"] = sorted(delta_acc.keys())
                    if "steps" in combined_vals:
                        rec["steps"] = int(combined_vals["steps"])
                    if combined_vals.get("final_summary"):
                        rec["result_summary"] = str(combined_vals["final_summary"])
                    if "structured" in combined_vals:
                        rec["structured"] = combined_vals["structured"]

                # If follow-up instructions were enqueued, continue on the same thread
                queue = self._queued_followups.get(task_id)
                if queue and len(queue) > 0 and task_id not in self._cancelling:
                    next_msg = queue.popleft()
                    rec["status"] = "running"
                    rec["last_action"] = "running queued follow-up"
                    rec["delivered"] = False
                    rec["last_updated_at"] = _utc_now_iso()
                    await self._store.put(parent_thread_id, rec, delta=delta_acc)
                    current_input = self._build_followup_input(
                        spec,
                        next_msg,
                        prior_vals=combined_vals,
                        max_steps=max_steps,
                    )
                    continue

                rec["status"] = "success"
                rec["error"] = None
                rec["last_action"] = "completed"
                rec["last_updated_at"] = _utc_now_iso()
                await self._store.put(parent_thread_id, rec, delta=delta_acc)
                emit_custom_event(
                    "async_task_completed",
                    {
                        "task_id": task_id,
                        "parent_thread_id": parent_thread_id,
                        "status": "success",
                        "files_changed": rec["files_changed"],
                    },
                )
                return

            except asyncio.CancelledError:
                # Preserve partial checkpointed delta & steps on cancel or interrupt
                vals = await self._safe_get_state_values(target_graph, run_cfg)
                delta_acc = merge_files(delta_acc, vals.get("delta"))
                rec["files_changed"] = sorted(delta_acc.keys())
                if "steps" in vals:
                    rec["steps"] = int(vals["steps"])

                if task_id in self._interrupting:
                    rec["status"] = "interrupted"
                    rec["last_action"] = "interrupted for follow-up"
                else:
                    rec["status"] = "cancelled"
                    rec["last_action"] = "cancelled"
                    rec["error"] = "Cancelled by supervisor."
                rec["last_updated_at"] = _utc_now_iso()
                await self._store.put(parent_thread_id, rec, delta=delta_acc)
                raise

            except (asyncio.TimeoutError, TimeoutError):
                vals = await self._safe_get_state_values(target_graph, run_cfg)
                delta_acc = merge_files(delta_acc, vals.get("delta"))
                rec["files_changed"] = sorted(delta_acc.keys())
                rec["status"] = "timeout"
                rec["error"] = (
                    f"Async sub-agent timed out after {self._settings.async_task_timeout_s}s."
                )
                rec["last_action"] = "timed out"
                rec["last_updated_at"] = _utc_now_iso()
                await self._store.put(parent_thread_id, rec, delta=delta_acc)
                return

            except Exception as exc:
                rec["status"] = "error"
                rec["error"] = f"{type(exc).__name__}: {exc}"
                rec["last_action"] = "failed"
                rec["last_updated_at"] = _utc_now_iso()
                await self._store.put(parent_thread_id, rec, delta=delta_acc)
                return

    async def check(
        self,
        task_id: str,
        *,
        current_files: dict[str, VFSRecord] | None = None,
    ) -> tuple[AsyncTaskRecord, dict[str, VFSRecord], list[str]]:
        """Check status/progress of a background task and merge its delta if newly completed."""
        entry = await self._store.get(task_id)
        if entry is None:
            raise KeyError(f"Unknown async task_id {task_id!r}.")

        rec = entry.record
        rec["last_checked_at"] = _utc_now_iso()
        committed_delta: dict[str, VFSRecord] = {}
        conflicts: list[str] = []

        if rec["status"] in TERMINAL_ASYNC_STATUSES and not rec["delivered"]:
            if entry.delta:
                committed_delta, conflicts_map = merge_worker_deltas(
                    current_files,
                    [(task_id, entry.delta, rec.get("base_versions"))],
                )
                conflicts = conflicts_map.get(task_id, [])
            rec["delivered"] = True
            await self._store.put(
                entry.parent_thread_id,
                rec,
                delta=entry.delta,
                conflicts=conflicts,
            )
        else:
            await self._store.put(entry.parent_thread_id, rec)

        return dict(rec), committed_delta, conflicts  # type: ignore[return-value]

    async def update(
        self,
        task_id: str,
        message: str,
        *,
        strategy: Literal["interrupt", "enqueue"] | None = None,
        current_files: dict[str, VFSRecord] | None = None,
    ) -> tuple[AsyncTaskRecord, str]:
        """Send follow-up instructions to a background sub-agent on its existing thread."""
        if not message or not message.strip():
            raise ValueError("Follow-up message cannot be empty.")

        async with self._lock_for(task_id):
            entry = await self._store.get(task_id)
            if entry is None:
                raise KeyError(f"Unknown async task_id {task_id!r}.")

            rec = entry.record
            if rec["status"] == "cancelled":
                raise RuntimeError(
                    f"Async task {task_id!r} was cancelled and cannot receive updates."
                )

            spec = self._registry.require(rec["subagent_type"])
            target_graph = self._resolve_target_graph(spec)
            effective_strategy = (
                strategy
                or spec.update_strategy
                or self._settings.async_update_strategy
            )
            max_steps = (
                self._settings.worker_recursion_limit
                if isinstance(spec, CompiledSubAgentSpec)
                else (spec.max_steps or self._settings.worker_recursion_limit)
            )
            bg_task = self._active_tasks.get(task_id)
            is_running = bg_task is not None and not bg_task.done()

            if effective_strategy == "enqueue" and is_running:
                queue = self._queued_followups.setdefault(task_id, deque())
                queue.append(message.strip())
                rec["last_updated_at"] = _utc_now_iso()
                rec["last_action"] = f"queued follow-up ({len(queue)} pending)"
                await self._store.put(entry.parent_thread_id, rec)
                return dict(rec), "queued"  # type: ignore[return-value]

            # Interrupt active run if running, then restart on same thread_id
            if is_running and bg_task is not None:
                self._interrupting.add(task_id)
                bg_task.cancel()
                try:
                    await bg_task
                except (asyncio.CancelledError, Exception):
                    pass
                finally:
                    self._interrupting.discard(task_id)

            self._queued_followups.pop(task_id, None)
            self._cancelling.discard(task_id)

            # Re-read entry after possible partial delta checkpointing during cancel
            latest = await self._store.get(task_id)
            if latest is not None:
                entry = latest
                rec = latest.record

            # Repair any dangling tool_calls in the thread checkpoint before adding HumanMessage
            run_cfg = {"configurable": {"thread_id": task_id}}
            prior_vals = await self._safe_get_state_values(target_graph, run_cfg)
            graph_input = self._build_followup_input(
                spec,
                message.strip(),
                prior_vals=prior_vals,
                max_steps=max_steps,
            )
            if current_files is not None:
                rec["base_versions"] = _snapshot_file_versions(current_files)

            rec["status"] = "running"
            rec["error"] = None
            rec["result_summary"] = None
            rec["delivered"] = False
            rec["last_action"] = "restarted with follow-up"
            rec["last_updated_at"] = _utc_now_iso()
            await self._store.put(entry.parent_thread_id, rec)

            self._spawn_worker_coro(
                task_id=task_id,
                parent_thread_id=entry.parent_thread_id,
                graph_input=graph_input,
                max_steps=max_steps,
            )
            return dict(rec), "started"  # type: ignore[return-value]

    async def cancel(self, task_id: str) -> AsyncTaskRecord:
        """Cancel an active or pending background sub-agent while preserving partial progress."""
        async with self._lock_for(task_id):
            entry = await self._store.get(task_id)
            if entry is None:
                raise KeyError(f"Unknown async task_id {task_id!r}.")

            self._queued_followups.pop(task_id, None)
            bg_task = self._active_tasks.get(task_id)
            if bg_task is not None and not bg_task.done():
                self._cancelling.add(task_id)
                bg_task.cancel()
                try:
                    await bg_task
                except (asyncio.CancelledError, Exception):
                    pass
                finally:
                    self._cancelling.discard(task_id)

            latest = await self._store.get(task_id)
            assert latest is not None
            rec = latest.record
            if rec["status"] in ("pending", "running", "waiting", "interrupted"):
                rec["status"] = "cancelled"
                rec["last_action"] = "cancelled"
                rec["error"] = rec.get("error") or "Cancelled by supervisor."
                rec["last_updated_at"] = _utc_now_iso()
                await self._store.put(latest.parent_thread_id, rec)

            return dict(rec)  # type: ignore[return-value]

    async def list_tasks(
        self,
        *,
        parent_thread_id: str | None = None,
        status_filter: AsyncStatus | None = None,
    ) -> list[AsyncTaskRecord]:
        """List tracked async sub-agent tasks, optionally filtered by parent thread and status."""
        entries = await self._store.list_for_parent(parent_thread_id)
        records = [dict(e.record) for e in entries]
        if status_filter is not None:
            records = [r for r in records if r["status"] == status_filter]
        return records  # type: ignore[return-value]

    async def ingest_completed(
        self,
        parent_thread_id: str,
        *,
        current_files: dict[str, VFSRecord] | None = None,
    ) -> dict[str, Any]:
        """Collect newly finished undelivered async tasks and prepare supervisor state updates."""
        entries = await self._store.list_for_parent(parent_thread_id)
        pending_delivery = [
            e
            for e in entries
            if e.record["status"] in TERMINAL_ASYNC_STATUSES and not e.record["delivered"]
        ]
        if not pending_delivery:
            return {}

        deltas_input = [
            (e.record["task_id"], e.delta, e.record.get("base_versions"))
            for e in pending_delivery
            if e.delta
        ]
        merged_delta, conflicts_by_task = (
            merge_worker_deltas(current_files, deltas_input)
            if deltas_input
            else ({}, {})
        )

        notifications: list[HumanMessage] = []
        updated_records: dict[str, AsyncTaskRecord] = {}

        for entry in pending_delivery:
            rec = entry.record
            t_id = rec["task_id"]
            conflicts = conflicts_by_task.get(t_id, [])
            rec["delivered"] = True
            rec["last_updated_at"] = _utc_now_iso()
            await self._store.put(
                parent_thread_id,
                rec,
                delta=entry.delta,
                conflicts=conflicts,
            )
            updated_records[t_id] = dict(rec)  # type: ignore[assignment]

            lines = [
                f"[Async sub-agent finished | task_id={t_id} | subagent={rec['subagent_type']} "
                f"| status={rec['status']}]"
            ]
            if rec.get("result_summary"):
                lines.append(str(rec["result_summary"]))
            if rec.get("error"):
                lines.append(f"Error: {rec['error']}")
            if rec.get("files_changed"):
                lines.append(f"Files changed: {', '.join(rec['files_changed'])}")
            if conflicts:
                lines.append("Conflicts: " + "; ".join(conflicts))

            notifications.append(
                HumanMessage(
                    content="\n".join(lines),
                    additional_kwargs={
                        "notification": {
                            "source": "async_subagent",
                            "data": {
                                "task_id": t_id,
                                "subagent_type": rec["subagent_type"],
                                "status": rec["status"],
                                "files_changed": list(rec.get("files_changed") or []),
                                "conflicts": conflicts,
                            },
                        }
                    },
                )
            )

        update: dict[str, Any] = {
            "messages": notifications,
            "async_tasks": updated_records,
        }
        if merged_delta:
            update["files"] = merged_delta
        return update

    async def shutdown(self) -> None:
        """Cancel all running background tasks cleanly."""
        self._queued_followups.clear()
        running = [t for t in self._active_tasks.values() if not t.done()]
        for task in running:
            task.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)


_DEFAULT_TASK_MANAGER: AsyncTaskManager | None = None


def get_async_task_manager() -> AsyncTaskManager:
    """Return the singleton default AsyncTaskManager."""
    global _DEFAULT_TASK_MANAGER
    if _DEFAULT_TASK_MANAGER is None:
        _DEFAULT_TASK_MANAGER = AsyncTaskManager()
    return _DEFAULT_TASK_MANAGER


def _resolve_manager_and_parent(ctx: ToolContext) -> tuple[AsyncTaskManager, str]:
    manager = ctx.task_manager or get_async_task_manager()
    parent_thread_id = ctx.run_ctx.thread_id if ctx.run_ctx is not None else "default_thread"
    return manager, parent_thread_id


def _subtask_record_to_async_record(st: Any) -> AsyncTaskRecord:
    """Convert a durable `SubtaskRecord` into an `AsyncTaskRecord` for orchestrator state."""
    inp = st.input if isinstance(st.input, dict) else {}
    res = st.result if isinstance(st.result, dict) else {}
    status_map = {
        "blocked": "pending",
        "pending": "pending",
        "running": "running",
        "waiting": "waiting",
        "success": "success",
        "error": "error",
        "cancelled": "cancelled",
    }
    mapped_status: AsyncStatus = status_map.get(st.status, "pending")  # type: ignore[assignment]
    return AsyncTaskRecord(
        task_id=str(st.task_id),
        subagent_type=st.agent_type,
        description=str(inp.get("description") or ""),
        status=mapped_status,
        steps=int(res.get("steps") or st.attempt or 0),
        last_action=str(res.get("last_action") or st.status),
        created_at=st.created_at.isoformat() if hasattr(st.created_at, "isoformat") else str(st.created_at),
        last_checked_at=_utc_now_iso(),
        last_updated_at=st.updated_at.isoformat() if hasattr(st.updated_at, "isoformat") else str(st.updated_at),
        base_versions=dict(inp.get("base_versions") or {}),
        result_summary=str(res["summary"]) if res.get("summary") is not None else None,
        structured=res.get("structured") if isinstance(res.get("structured"), dict) else (
            {"interrupts": res["interrupts"]} if res.get("interrupts") else None
        ),
        error=st.error,
        files_changed=list(res.get("files_changed") or []),
        delivered=bool(inp.get("delivered", False)),
    )


async def ingest_durable_detached_subtasks(
    subtask_store: Any,
    parent_thread_id: str,
    *,
    current_files: dict[str, VFSRecord] | None = None,
) -> dict[str, Any]:
    """Ingest newly finished durable detached async subtasks (`start_async_task` in QueueWorker)."""
    if not hasattr(subtask_store, "list_subtasks_for_thread"):
        return {}
    all_detached = await subtask_store.list_subtasks_for_thread(
        parent_thread_id,
        detached_only=True,
    )
    pending_delivery = [
        st
        for st in all_detached
        if st.status in ("success", "error", "cancelled")
        and not bool((st.input or {}).get("delivered", False))
    ]
    if not pending_delivery:
        return {}

    deltas_input = [
        (
            str(st.task_id),
            dict((st.result or {}).get("delta") or {}),
            (st.input or {}).get("base_versions"),
        )
        for st in pending_delivery
        if isinstance(st.result, dict) and st.result.get("delta")
    ]
    merged_delta, conflicts_by_task = (
        merge_worker_deltas(current_files, deltas_input)
        if deltas_input
        else ({}, {})
    )

    notifications: list[HumanMessage] = []
    updated_records: dict[str, AsyncTaskRecord] = {}
    for st in pending_delivery:
        tid = str(st.task_id)
        await subtask_store.mark_subtask_delivered(st.task_id)
        rec = _subtask_record_to_async_record(st)
        rec["delivered"] = True
        updated_records[tid] = rec
        conflicts = conflicts_by_task.get(tid, [])

        lines = [
            f"[Async sub-agent finished | task_id={tid} | subagent={st.agent_type} "
            f"| status={st.status}]"
        ]
        if rec.get("result_summary"):
            lines.append(str(rec["result_summary"]))
        if rec.get("error"):
            lines.append(f"Error: {rec['error']}")
        if rec.get("files_changed"):
            lines.append(f"Files changed: {', '.join(rec['files_changed'])}")
        if conflicts:
            lines.append("Conflicts: " + "; ".join(conflicts))

        notifications.append(
            HumanMessage(
                content="\n".join(lines),
                additional_kwargs={
                    "notification": {
                        "source": "async_subagent",
                        "data": {
                            "task_id": tid,
                            "subagent_type": st.agent_type,
                            "status": st.status,
                            "files_changed": list(rec.get("files_changed") or []),
                            "conflicts": conflicts,
                        },
                    }
                },
            )
        )

    update: dict[str, Any] = {
        "messages": notifications,
        "async_tasks": updated_records,
    }
    if merged_delta:
        update["files"] = merged_delta
    return update


async def execute_start_async_task(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> ToolOutcome:
    """Executor for `start_async_task`: launches a durable (QueueWorker) or in-process background sub-agent."""
    parent_thread_id = ctx.run_ctx.thread_id if ctx.run_ctx is not None else "default_thread"
    base_files = await session.snapshot() if session is not None else merge_files(ctx.state_files, None)

    subagent_type = str(args.get("subagent_type") or "general-purpose").strip()
    description = str(args.get("description") or "").strip()
    context_files = args.get("context_files") or []
    output_path = str(args.get("output_path") or "").strip()

    # Unified durable path in QueueWorker mode: backed by `agent_subtasks` so tasks survive
    # worker crashes, obey DualConcurrencyScheduler, and support cross-pod check/update/cancel.
    if ctx.subtask_dispatcher is not None and ctx.parent_run_id:
        from harness.agent_server.subtasks.models import SubtaskSpecInput

        cfg = ctx.settings or Settings()
        reg = ctx.subagent_registry or get_subagent_registry()
        spec = reg.get(subagent_type)
        if spec is None:
            available = ", ".join(reg.names())
            raise ValueError(
                f"Unknown subagent_type {subagent_type!r}. Available sub-agents: {available}."
            )
        if not spec.async_enabled:
            raise PermissionError(
                f"Sub-agent {subagent_type!r} is disabled for async background execution."
            )
        if not description:
            raise ValueError("Task description cannot be empty.")

        subtask_store = ctx.subtask_dispatcher._subtask_store
        existing_detached = await subtask_store.list_subtasks_for_thread(
            parent_thread_id, detached_only=True
        )
        active_count = sum(
            1 for s in existing_detached if s.status in ("blocked", "pending", "running", "waiting")
        )
        if active_count >= cfg.max_concurrent_async_tasks:
            raise RuntimeError(
                f"Reached max_concurrent_async_tasks limit ({cfg.max_concurrent_async_tasks}) "
                f"for thread {parent_thread_id!r}."
            )

        temp_id = uuid.uuid4()
        norm_ctx_files, norm_output_path = _validate_task_paths(
            context_files,
            output_path,
            work_dir=f"/work/{temp_id}",
        )
        base_versions = _snapshot_file_versions(base_files)
        user_id = ctx.run_ctx.user_id if ctx.run_ctx is not None else "default_user"
        spec_in = SubtaskSpecInput(
            task_id=temp_id,
            agent_type=subagent_type,
            idempotency_key=f"async:{ctx.tool_call_id or temp_id.hex}:{temp_id.hex[:8]}",
            tool_call_id=ctx.tool_call_id or str(temp_id),
            input={
                "detached": True,
                "delivered": False,
                "description": description,
                "context_files": norm_ctx_files,
                "output_path": norm_output_path,
                "tool_call_id": ctx.tool_call_id or str(temp_id),
                "user_id": user_id,
                "base_files": merge_files(base_files, None),
                "base_versions": base_versions,
            },
        )
        records = await ctx.subtask_dispatcher.dispatch_subtasks(
            parent_run_id=ctx.parent_run_id,
            parent_thread_id=parent_thread_id,
            specs=[spec_in],
        )
        st = records[0]
        record = _subtask_record_to_async_record(st)
        payload = {
            "task_id": record["task_id"],
            "subagent_type": record["subagent_type"],
            "status": record["status"],
            "durable": True,
            "message": (
                f"Started durable async sub-agent {record['subagent_type']!r} in the background. "
                "Continue other work or respond to the user; do not poll immediately."
            ),
        }
        return ToolOutcome(
            content=json.dumps(payload),
            state_update={"async_tasks": {record["task_id"]: record}},
        )

    manager, parent_thread_id = _resolve_manager_and_parent(ctx)
    record = await manager.start(
        parent_thread_id=parent_thread_id,
        subagent_type=subagent_type,
        description=description,
        context_files=context_files,
        output_path=output_path,
        base_files=base_files,
        run_ctx=ctx.run_ctx,
    )
    payload = {
        "task_id": record["task_id"],
        "subagent_type": record["subagent_type"],
        "status": record["status"],
        "message": (
            f"Started async sub-agent {record['subagent_type']!r} in the background. "
            "Continue other work or respond to the user; do not poll immediately."
        ),
    }
    return ToolOutcome(
        content=json.dumps(payload),
        state_update={"async_tasks": {record["task_id"]: record}},
    )


async def execute_check_async_task(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> ToolOutcome:
    """Executor for `check_async_task`: inspects live progress (durable or in-process) and merges completed files."""
    task_id = str(args.get("task_id") or "").strip()
    if not task_id:
        raise ValueError("task_id is required.")
    current_files = await session.snapshot() if session is not None else merge_files(ctx.state_files, None)

    if ctx.subtask_dispatcher is not None:
        try:
            subtask_store = ctx.subtask_dispatcher._subtask_store
            st = await subtask_store.get_subtask(task_id)
        except ValueError:
            st = None
        if st is not None:
            record = _subtask_record_to_async_record(st)
            committed_delta: dict[str, VFSRecord] = {}
            conflicts: list[str] = []
            if st.status in ("success", "error", "cancelled") and not record["delivered"]:
                raw_delta = (st.result or {}).get("delta") if isinstance(st.result, dict) else None
                if isinstance(raw_delta, dict) and raw_delta:
                    committed_delta, cmap = merge_worker_deltas(
                        current_files,
                        [(str(st.task_id), raw_delta, (st.input or {}).get("base_versions"))],
                    )
                    conflicts = cmap.get(str(st.task_id), [])
                await subtask_store.mark_subtask_delivered(st.task_id)
                record["delivered"] = True
            payload: dict[str, Any] = {
                "task_id": record["task_id"],
                "subagent_type": record["subagent_type"],
                "status": record["status"],
                "steps": record["steps"],
                "last_action": record["last_action"],
                "files_changed": record["files_changed"],
                "result": record.get("result_summary"),
                "structured": record.get("structured"),
                "error": record.get("error"),
                "durable": True,
            }
            if conflicts:
                payload["conflicts"] = conflicts
            update: dict[str, Any] = {"async_tasks": {task_id: record}}
            if committed_delta:
                update["files"] = committed_delta
            return ToolOutcome(content=json.dumps(payload), state_update=update)

    manager, _ = _resolve_manager_and_parent(ctx)
    record, committed_delta, conflicts = await manager.check(
        task_id,
        current_files=current_files,
    )
    payload = {
        "task_id": record["task_id"],
        "subagent_type": record["subagent_type"],
        "status": record["status"],
        "steps": record["steps"],
        "last_action": record["last_action"],
        "files_changed": record["files_changed"],
        "result": record.get("result_summary"),
        "structured": record.get("structured"),
        "error": record.get("error"),
    }
    if conflicts:
        payload["conflicts"] = conflicts

    update = {"async_tasks": {task_id: record}}
    if committed_delta:
        update["files"] = committed_delta
    return ToolOutcome(content=json.dumps(payload), state_update=update)


async def execute_update_async_task(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> ToolOutcome:
    """Executor for `update_async_task`: sends follow-up instructions across pods or in-process."""
    task_id = str(args.get("task_id") or "").strip()
    message = str(args.get("message") or "").strip()
    strategy = args.get("strategy")
    if not task_id:
        raise ValueError("task_id is required.")
    current_files = await session.snapshot() if session is not None else merge_files(ctx.state_files, None)

    if ctx.subtask_dispatcher is not None:
        try:
            subtask_store = ctx.subtask_dispatcher._subtask_store
            st_existing = await subtask_store.get_subtask(task_id)
        except ValueError:
            st_existing = None
        if st_existing is not None:
            cfg = ctx.settings or Settings()
            eff_strategy = str(strategy or cfg.async_update_strategy)
            updated_st, was_running = await subtask_store.requeue_subtask_with_followup(
                task_id=st_existing.task_id,
                message=message,
                strategy=eff_strategy,
                base_versions=_snapshot_file_versions(current_files),
            )
            broker = ctx.subtask_dispatcher._broker
            if was_running and eff_strategy == "interrupt":
                await broker.publish_subtask_control(
                    str(updated_st.task_id),
                    "cancel",
                    {"reason": "followup_interrupt"},
                )
            if updated_st.status == "pending":
                await broker.publish_wake(str(updated_st.task_id))
            record = _subtask_record_to_async_record(updated_st)
            action_taken = "queued" if (eff_strategy == "enqueue" and was_running) else "started"
            payload = {
                "task_id": record["task_id"],
                "status": record["status"],
                "action": action_taken,
                "last_action": record["last_action"],
                "durable": True,
            }
            return ToolOutcome(
                content=json.dumps(payload),
                state_update={"async_tasks": {task_id: record}},
            )

    manager, _ = _resolve_manager_and_parent(ctx)
    record, action_taken = await manager.update(
        task_id,
        message,
        strategy=strategy,
        current_files=current_files,
    )
    payload = {
        "task_id": record["task_id"],
        "status": record["status"],
        "action": action_taken,
        "last_action": record["last_action"],
    }
    return ToolOutcome(
        content=json.dumps(payload),
        state_update={"async_tasks": {task_id: record}},
    )


async def execute_cancel_async_task(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> ToolOutcome:
    """Executor for `cancel_async_task`: cancels a background task across pods or in-process."""
    del session
    task_id = str(args.get("task_id") or "").strip()
    if not task_id:
        raise ValueError("task_id is required.")

    if ctx.subtask_dispatcher is not None:
        try:
            subtask_store = ctx.subtask_dispatcher._subtask_store
            st_existing = await subtask_store.get_subtask(task_id)
        except ValueError:
            st_existing = None
        if st_existing is not None:
            cancelled_st, was_running = await subtask_store.cancel_single_subtask(
                task_id=st_existing.task_id,
                reason="Cancelled by supervisor.",
            )
            if was_running:
                await ctx.subtask_dispatcher._broker.publish_subtask_control(
                    str(cancelled_st.task_id),
                    "cancel",
                    {"reason": "supervisor_cancel"},
                )
            record = _subtask_record_to_async_record(cancelled_st)
            payload = {
                "task_id": record["task_id"],
                "status": record["status"],
                "files_changed": record["files_changed"],
                "durable": True,
                "message": f"Task {task_id} status is now {record['status']!r}.",
            }
            return ToolOutcome(
                content=json.dumps(payload),
                state_update={"async_tasks": {task_id: record}},
            )

    manager, _ = _resolve_manager_and_parent(ctx)
    record = await manager.cancel(task_id)
    payload = {
        "task_id": record["task_id"],
        "status": record["status"],
        "files_changed": record["files_changed"],
        "message": f"Task {task_id} status is now {record['status']!r}.",
    }
    return ToolOutcome(
        content=json.dumps(payload),
        state_update={"async_tasks": {task_id: record}},
    )


async def execute_list_async_tasks(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> ToolOutcome:
    """Executor for `list_async_tasks`: returns live statuses of tracked background tasks."""
    del session
    parent_thread_id = ctx.run_ctx.thread_id if ctx.run_ctx is not None else "default_thread"
    status_filter = args.get("status_filter")

    records: list[AsyncTaskRecord] = []
    seen_ids: set[str] = set()
    if ctx.subtask_dispatcher is not None:
        subtask_store = ctx.subtask_dispatcher._subtask_store
        durable_list = await subtask_store.list_subtasks_for_thread(
            parent_thread_id,
            detached_only=True,
        )
        for st in durable_list:
            rec = _subtask_record_to_async_record(st)
            if status_filter is None or rec["status"] == status_filter:
                records.append(rec)
                seen_ids.add(rec["task_id"])

    if ctx.task_manager is not None or ctx.subtask_dispatcher is None:
        manager, _ = _resolve_manager_and_parent(ctx)
        for rec in await manager.list_tasks(
            parent_thread_id=parent_thread_id,
            status_filter=status_filter,
        ):
            if rec["task_id"] not in seen_ids:
                records.append(rec)
                seen_ids.add(rec["task_id"])

    summary_rows = [
        {
            "task_id": r["task_id"],
            "subagent_type": r["subagent_type"],
            "status": r["status"],
            "steps": r["steps"],
            "last_action": r["last_action"],
            "files_changed": r["files_changed"],
            "delivered": r["delivered"],
        }
        for r in records
    ]
    return ToolOutcome(content=json.dumps({"tasks": summary_rows}))


def make_ingest_async_node(*, task_manager: AsyncTaskManager | None = None):
    """Create a LangGraph node that ingests finished async sub-agent results before orchestrator."""

    async def _ingest_async_node(
        state: HarnessState | dict[str, Any],
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> dict[str, Any]:
        manager = task_manager or get_async_task_manager()
        parent_thread_id = "default_thread"
        if config is not None and isinstance(config, dict) and "configurable" in config:
            try:
                parent_thread_id = extract_run_context(config).thread_id
            except Exception:
                parent_thread_id = str(
                    (config.get("configurable") or {}).get("thread_id") or "default_thread"
                )
        return await manager.ingest_completed(
            parent_thread_id,
            current_files=state.get("files"),
        )

    return _ingest_async_node


ingest_async_results_node = make_ingest_async_node()
