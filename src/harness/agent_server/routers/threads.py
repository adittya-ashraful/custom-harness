"""FastAPI router for thread lifecycle and read-only checkpoint state/history inspection."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from harness.agent_server.auth import (
    AuthPrincipal,
    assert_owns_resource,
    enforce_tenant_user_id,
    require_auth,
)
from harness.agent_server.pubsub.base import to_json_safe
from harness.agent_server.queue.models import QueueConflictError
from harness.agent_server.runtime import AgentServerRuntime
from harness.agent_server.schemas import (
    ThreadCreateRequest,
    ThreadResponse,
    ThreadSearchRequest,
    ThreadStateResponse,
    ThreadStateUpdateRequest,
)
from harness.core.events import parse_todo_counts
from harness.core.settings import ConfigurationError
from harness.state import is_live_file


def _default_get_runtime(request: Request) -> AgentServerRuntime:
    runtime = getattr(request.app.state, "runtime", None)
    if isinstance(runtime, AgentServerRuntime):
        return runtime
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="AgentServerRuntime is not initialized on app.state.",
    )


def create_threads_router(
    *,
    get_runtime: Callable[[Request], AgentServerRuntime] | None = None,
    prefix: str = "/api/v1/threads",
    tags: list[str] | None = None,
) -> APIRouter:
    """Create `/api/v1/threads` router handling thread metadata and read-only state queries."""
    resolver = get_runtime or _default_get_runtime
    router = APIRouter(prefix=prefix, tags=tags or ["threads"])

    @router.post("", response_model=ThreadResponse, status_code=status.HTTP_201_CREATED)
    async def create_thread(
        payload: ThreadCreateRequest,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Create a persistent thread without executing any agent code."""
        effective_user = enforce_tenant_user_id(principal, payload.user_id)
        try:
            rec = await runtime.queue_store.create_thread(
                thread_id=payload.thread_id,
                user_id=effective_user,
                metadata=payload.metadata,
                if_exists=payload.if_exists,
            )
            return rec.to_dict()
        except QueueConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @router.get("", response_model=list[ThreadResponse])
    async def list_threads(
        user_id: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> list[dict[str, Any]]:
        """List persistent threads ordered by most recently updated."""
        effective_user = (
            enforce_tenant_user_id(principal, user_id)
            if (principal.authenticated and not principal.is_admin and principal.user_id)
            else user_id
        )
        threads = await runtime.queue_store.list_threads(user_id=effective_user, limit=limit)
        return [t.to_dict() for t in threads]

    @router.post("/search", response_model=list[ThreadResponse])
    async def search_threads(
        payload: ThreadSearchRequest,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> list[dict[str, Any]]:
        """Search threads by `user_id`, `status`, and metadata key/value filters."""
        effective_user = (
            enforce_tenant_user_id(principal, payload.user_id)
            if (principal.authenticated and not principal.is_admin and principal.user_id)
            else payload.user_id
        )
        threads = await runtime.queue_store.search_threads(
            user_id=effective_user,
            status=payload.status,
            metadata=payload.metadata,
            limit=payload.limit,
        )
        return [t.to_dict() for t in threads]

    @router.get("/{thread_id}", response_model=ThreadResponse)
    async def get_thread(
        thread_id: str,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Fetch metadata and current status for a single thread."""
        rec = await runtime.queue_store.get_thread(thread_id)
        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown thread {thread_id!r}.",
            )
        assert_owns_resource(principal, rec.user_id, resource_label="thread")
        return rec.to_dict()

    @router.delete("/{thread_id}")
    async def delete_thread(
        thread_id: str,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Cancel active runs/subtasks and permanently delete a thread record."""
        rec = await runtime.queue_store.get_thread(thread_id)
        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown thread {thread_id!r}.",
            )
        assert_owns_resource(principal, rec.user_id, resource_label="thread")
        runs = await runtime.queue_store.list_runs(thread_id, limit=200)
        for r in runs:
            if r.status in ("pending", "running", "waiting_for_subtasks"):
                try:
                    _, needs_sig = await runtime.queue_store.request_cancel(
                        run_id=r.run_id,
                        thread_id=thread_id,
                    )
                    if needs_sig:
                        await runtime.pubsub_broker.publish_control(
                            r.run_id,
                            "cancel",
                            {"reason": "thread_deleted"},
                        )
                    await runtime.orchestration_manager.cancel_parent_subtasks(
                        r.run_id,
                        reason="Parent thread deleted.",
                    )
                except Exception:
                    pass
        deleted = await runtime.queue_store.delete_thread(thread_id)
        return {"deleted": deleted, "thread_id": thread_id}

    @router.get("/{thread_id}/state", response_model=ThreadStateResponse)
    async def get_thread_state(
        thread_id: str,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Read current checkpointed state directly from Postgres/Checkpointer (no graph execution)."""
        thread = await runtime.queue_store.get_thread(thread_id)
        if thread is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown thread {thread_id!r}.",
            )
        assert_owns_resource(principal, thread.user_id, resource_label="thread")

        checkpoint_id: str | None = None
        values: dict[str, Any] = {}
        cp = runtime.checkpointer
        if cp is not None:
            cfg = {"configurable": {"thread_id": thread_id}}
            if hasattr(cp, "aget_tuple"):
                tup = await cp.aget_tuple(cfg)
            else:
                tup = cp.get_tuple(cfg)
            if tup is not None:
                checkpoint = tup.checkpoint or {}
                checkpoint_id = str(checkpoint.get("id") or "") or None
                values = dict(checkpoint.get("channel_values") or {})

        raw_files = values.get("files") or {}
        live_files = {
            path: rec["content"]
            for path, rec in raw_files.items()
            if is_live_file(rec)
        }
        todo_content = live_files.get("/todo.md", "")
        todo_counts = parse_todo_counts(todo_content) if todo_content else None

        # Surface pending interrupts from latest interrupted run if thread is interrupted
        pending_interrupts: list[Any] = []
        if thread.status == "interrupted":
            recent_runs = await runtime.queue_store.list_runs(thread_id, limit=10)
            for r in recent_runs:
                if r.status == "interrupted" and r.interrupts:
                    pending_interrupts = list(r.interrupts)
                    break

        return {
            "thread_id": thread.thread_id,
            "user_id": thread.user_id,
            "status": thread.status,
            "checkpoint_id": checkpoint_id,
            "messages": to_json_safe(list(values.get("messages") or [])),
            "files": live_files,
            "todo_counts": todo_counts,
            "summary": str(values.get("summary") or ""),
            "async_tasks": to_json_safe(dict(values.get("async_tasks") or {})),
            "interrupts": to_json_safe(pending_interrupts),
        }

    @router.post("/{thread_id}/state", status_code=status.HTTP_202_ACCEPTED)
    async def update_thread_state(
        thread_id: str,
        payload: ThreadStateUpdateRequest,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Enqueue a durable state-update command (`Command(update=...)`) for `thread_id`."""
        thread = await runtime.queue_store.get_thread(thread_id)
        if thread is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown thread {thread_id!r}.",
            )
        assert_owns_resource(principal, thread.user_id, resource_label="thread")
        effective_user = enforce_tenant_user_id(principal, payload.user_id)

        run_cfg: dict[str, Any] = {"state_update_only": True}
        if payload.as_node:
            run_cfg["as_node"] = payload.as_node
        if payload.checkpoint_id:
            run_cfg["checkpoint_id"] = payload.checkpoint_id

        run, _ = await runtime.queue_store.create_run(
            thread_id=thread_id,
            user_id=effective_user,
            command={"update": dict(payload.values)},
            config=run_cfg,
            if_not_exists="reject",
            strict_resume=False,
        )
        await runtime.pubsub_broker.publish_wake(run.run_id)
        return {
            "thread_id": thread_id,
            "run_id": run.run_id,
            "status": run.status,
            "updated_keys": sorted(payload.values.keys()),
        }

    @router.get("/{thread_id}/history")
    async def get_thread_history(
        thread_id: str,
        limit: int = Query(default=20, ge=1, le=100),
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Read checkpoint history metadata for `thread_id` directly from the checkpointer."""
        thread = await runtime.queue_store.get_thread(thread_id)
        if thread is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown thread {thread_id!r}.",
            )
        assert_owns_resource(principal, thread.user_id, resource_label="thread")

        entries: list[dict[str, Any]] = []
        cp = runtime.checkpointer
        if cp is not None:
            cfg = {"configurable": {"thread_id": thread_id}}
            if hasattr(cp, "alist"):
                async for tup in cp.alist(cfg, limit=limit):
                    chkp = tup.checkpoint or {}
                    meta = tup.metadata or {}
                    entries.append(
                        {
                            "checkpoint_id": chkp.get("id"),
                            "ts": chkp.get("ts"),
                            "step": meta.get("step"),
                            "source": meta.get("source"),
                            "writes": to_json_safe(meta.get("writes")),
                        }
                    )
            elif hasattr(cp, "list"):
                for tup in cp.list(cfg, limit=limit):
                    chkp = tup.checkpoint or {}
                    meta = tup.metadata or {}
                    entries.append(
                        {
                            "checkpoint_id": chkp.get("id"),
                            "ts": chkp.get("ts"),
                            "step": meta.get("step"),
                            "source": meta.get("source"),
                            "writes": to_json_safe(meta.get("writes")),
                        }
                    )

        return {"thread_id": thread_id, "history": entries}

    return router
