"""FastAPI router for durable run queuing, real-time SSE streaming, cancel, and strict resume."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from sse_starlette.sse import EventSourceResponse

from harness.agent_server.auth import (
    AuthPrincipal,
    assert_owns_resource,
    enforce_tenant_user_id,
    require_auth,
)
from harness.agent_server.metrics import get_metrics_registry
from harness.agent_server.pubsub.base import to_json_safe
from harness.agent_server.queue.models import (
    TERMINAL_RUN_STATUSES,
    OnDisconnectMode,
    QueueConflictError,
    RunRecord,
)
from harness.agent_server.runtime import AgentServerRuntime
from harness.agent_server.schemas import (
    RunCreateRequest,
    RunResponse,
    RunResumeRequest,
)
from harness.agent_server.subtasks.models import SubtaskResponse
from harness.core.settings import ConfigurationError
from harness.mcp.auth import validate_mcp_url_ssrf


def _default_get_runtime(request: Request) -> AgentServerRuntime:
    runtime = getattr(request.app.state, "runtime", None)
    if isinstance(runtime, AgentServerRuntime):
        return runtime
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="AgentServerRuntime is not initialized on app.state.",
    )


async def _dispatch_signals(
    runtime: AgentServerRuntime,
    *,
    run_id: str,
    cancel_ids: list[str],
) -> None:
    """Publish cancel control signals (including child subtasks) and queue wake notification."""
    for cid in cancel_ids:
        await runtime.pubsub_broker.publish_control(cid, "cancel", {"reason": "multitask_interrupt"})
        await runtime.orchestration_manager.cancel_parent_subtasks(
            cid,
            reason="Parent run interrupted by multitask_strategy.",
        )
    await runtime.pubsub_broker.publish_wake(run_id)


def _synthesize_terminal_sse(run: RunRecord) -> list[dict[str, str]]:
    """Fallback SSE events when a run already finished and its short-TTL replay buffer expired."""
    events: list[dict[str, str]] = []
    if run.status == "interrupted":
        events.append(
            {
                "id": "1",
                "event": "interrupt",
                "data": json.dumps(
                    to_json_safe(
                        {
                            "run_id": run.run_id,
                            "thread_id": run.thread_id,
                            "interrupts": run.interrupts or [],
                        }
                    ),
                    separators=(",", ":"),
                ),
            }
        )
    elif run.status == "error":
        events.append(
            {
                "id": "1",
                "event": "error",
                "data": json.dumps(
                    {"run_id": run.run_id, "thread_id": run.thread_id, "error": run.error},
                    separators=(",", ":"),
                ),
            }
        )
    elif run.status == "cancelled":
        events.append(
            {
                "id": "1",
                "event": "cancelled",
                "data": json.dumps(
                    {"run_id": run.run_id, "thread_id": run.thread_id},
                    separators=(",", ":"),
                ),
            }
        )

    end_payload: dict[str, Any] = {
        "run_id": run.run_id,
        "thread_id": run.thread_id,
        "status": run.status,
    }
    if run.result is not None:
        end_payload["result"] = run.result
    if run.interrupts is not None:
        end_payload["interrupts"] = run.interrupts
    if run.error is not None:
        end_payload["error"] = run.error

    events.append(
        {
            "id": str(len(events) + 1),
            "event": "end",
            "data": json.dumps(to_json_safe(end_payload), separators=(",", ":")),
        }
    )
    return events


async def _sse_event_generator(
    request: Request,
    runtime: AgentServerRuntime,
    *,
    run_id: str,
    thread_id: str,
    last_event_id: str | None = None,
    on_disconnect: OnDisconnectMode = "continue",
) -> AsyncIterator[dict[str, Any]]:
    """Forward Redis Pub/Sub events (with replay deduplication) as SSE frames."""
    # Check if run already finished and replay buffer expired so we never hang
    buffered = await runtime.pubsub_broker.get_buffered_events(
        run_id,
        after_event_id=last_event_id,
    )
    if not buffered:
        existing = await runtime.queue_store.get_run(run_id, thread_id=thread_id)
        if existing is not None and existing.status in TERMINAL_RUN_STATUSES:
            # Only synthesize if the client hasn't already consumed past the end
            all_buf = await runtime.pubsub_broker.get_buffered_events(run_id)
            if not all_buf:
                for ev in _synthesize_terminal_sse(existing):
                    yield ev
                return
            # Buffer exists, meaning client's Last-Event-ID is already at/past the terminal event
            return

    sub_iter = runtime.pubsub_broker.subscribe_run_events(
        run_id,
        last_event_id=last_event_id,
    ).__aiter__()
    keepalive_s = runtime.settings.sse_keepalive_s
    next_task: asyncio.Task[Any] | None = None

    try:
        while True:
            if await request.is_disconnected():
                if on_disconnect == "cancel":
                    await _cancel_run_best_effort(runtime, run_id=run_id, thread_id=thread_id)
                return

            if next_task is None:
                next_task = asyncio.create_task(sub_iter.__anext__())

            done, _ = await asyncio.wait({next_task}, timeout=keepalive_s)
            if not done:
                # Non-cancelling keepalive: keep `next_task` alive so the underlying Pub/Sub
                # async generator is never cancelled or unsubscribed on quiet runs.
                if await request.is_disconnected():
                    if on_disconnect == "cancel":
                        await _cancel_run_best_effort(runtime, run_id=run_id, thread_id=thread_id)
                    return
                current = await runtime.queue_store.get_run(run_id, thread_id=thread_id)
                if current is not None and current.status in TERMINAL_RUN_STATUSES:
                    for synth in _synthesize_terminal_sse(current):
                        yield synth
                    return
                yield {"comment": "keepalive"}
                continue

            task = next_task
            next_task = None
            try:
                ev = task.result()
            except StopAsyncIteration:
                return

            yield ev.to_sse_dict()
            if ev.event == "end":
                return
    except asyncio.CancelledError:
        if on_disconnect == "cancel":
            await _cancel_run_best_effort(runtime, run_id=run_id, thread_id=thread_id)
        raise
    finally:
        if next_task is not None and not next_task.done():
            next_task.cancel()
            try:
                await next_task
            except (asyncio.CancelledError, StopAsyncIteration, Exception):
                pass
        if hasattr(sub_iter, "aclose"):
            await sub_iter.aclose()


async def _cancel_run_best_effort(
    runtime: AgentServerRuntime,
    *,
    run_id: str,
    thread_id: str,
) -> None:
    try:
        _, needs_signal = await runtime.queue_store.request_cancel(
            run_id=run_id,
            thread_id=thread_id,
        )
        if needs_signal:
            await runtime.pubsub_broker.publish_control(
                run_id,
                "cancel",
                {"reason": "client_disconnect"},
            )
        await runtime.orchestration_manager.cancel_parent_subtasks(
            run_id,
            reason="Parent run cancelled on client disconnect.",
        )
    except Exception:
        pass


async def _wait_for_run_terminal(
    runtime: AgentServerRuntime,
    *,
    run_id: str,
    thread_id: str,
    timeout_s: float = 300.0,
) -> RunRecord:
    """Wait via Pub/Sub + periodic polling until a run reaches a terminal status."""
    existing = await runtime.queue_store.get_run(run_id, thread_id=thread_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown run {run_id!r} on thread {thread_id!r}.",
        )
    if existing.status in TERMINAL_RUN_STATUSES:
        return existing

    async def _await_end() -> RunRecord:
        sub_iter = runtime.pubsub_broker.subscribe_run_events(run_id).__aiter__()
        next_task: asyncio.Task[Any] | None = None
        try:
            while True:
                if next_task is None:
                    next_task = asyncio.create_task(sub_iter.__anext__())
                done, _ = await asyncio.wait({next_task}, timeout=0.5)
                if not done:
                    cur = await runtime.queue_store.get_run(run_id, thread_id=thread_id)
                    if cur is not None and cur.status in TERMINAL_RUN_STATUSES:
                        return cur
                    continue
                task = next_task
                next_task = None
                try:
                    ev = task.result()
                except StopAsyncIteration:
                    break
                if ev.event == "end":
                    break
        finally:
            if next_task is not None and not next_task.done():
                next_task.cancel()
                try:
                    await next_task
                except (asyncio.CancelledError, StopAsyncIteration, Exception):
                    pass
            if hasattr(sub_iter, "aclose"):
                await sub_iter.aclose()
        final = await runtime.queue_store.get_run(run_id, thread_id=thread_id)
        if final is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run {run_id!r} disappeared.",
            )
        return final

    try:
        return await asyncio.wait_for(_await_end(), timeout=max(0.5, timeout_s))
    except (asyncio.TimeoutError, TimeoutError) as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Timed out after {timeout_s}s waiting for run {run_id!r} to finish.",
        ) from exc


def _prepare_run_create(
    runtime: AgentServerRuntime,
    payload: RunCreateRequest,
    *,
    idempotency_header: str | None = None,
    traceparent: str | None = None,
) -> tuple[dict[str, Any], str | None, str | None]:
    """Validate webhook SSRF + assistant graph_id and assemble run config."""
    if payload.webhook_url:
        try:
            validate_mcp_url_ssrf(
                payload.webhook_url,
                allow_private=runtime.settings.mcp_allow_private_urls,
            )
        except (PermissionError, ConfigurationError) as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    assistant = runtime.assistant_registry.get(payload.graph_id)
    if assistant is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown assistant graph_id {payload.graph_id!r}.",
        )

    run_cfg: dict[str, Any] = {
        **dict(assistant.config),
        "stream_mode": payload.stream_mode,
    }
    if assistant.system_prompt:
        run_cfg["assistant_system_prompt"] = assistant.system_prompt
    if payload.recursion_limit is not None:
        run_cfg["recursion_limit"] = payload.recursion_limit
    if payload.timeout_s is not None:
        run_cfg["timeout_s"] = payload.timeout_s
    if traceparent:
        run_cfg["traceparent"] = traceparent

    idem_key = payload.idempotency_key or idempotency_header
    return run_cfg, payload.webhook_url, idem_key


def create_runs_router(
    *,
    get_runtime: Callable[[Request], AgentServerRuntime] | None = None,
    prefix: str = "/api/v1/threads/{thread_id}/runs",
    tags: list[str] | None = None,
) -> APIRouter:
    """Create `/api/v1/threads/{thread_id}/runs` router for durable runs, SSE, cancel, and resume."""
    resolver = get_runtime or _default_get_runtime
    router = APIRouter(prefix=prefix, tags=tags or ["runs"])

    @router.post("", response_model=RunResponse, status_code=status.HTTP_201_CREATED)
    async def create_run(
        thread_id: str,
        payload: RunCreateRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        traceparent: str | None = Header(default=None, alias="traceparent"),
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Enqueue a pending run in Postgres and wake workers via Redis (no execution in API)."""
        effective_user = enforce_tenant_user_id(principal, payload.user_id)
        existing_thr = await runtime.queue_store.get_thread(thread_id)
        if existing_thr is not None:
            assert_owns_resource(principal, existing_thr.user_id, resource_label="thread")
        run_cfg, webhook_url, idem = _prepare_run_create(
            runtime,
            payload,
            idempotency_header=idempotency_key,
            traceparent=traceparent,
        )
        try:
            durability = payload.durability or runtime.settings.default_durability
            run, cancel_ids = await runtime.queue_store.create_run(
                thread_id=thread_id,
                user_id=effective_user,
                graph_id=payload.graph_id,
                input_data=payload.normalized_input(),
                command=payload.normalized_command(),
                config=run_cfg,
                multitask_strategy=payload.multitask_strategy,
                durability=durability,
                if_not_exists=payload.if_not_exists,
                after_seconds=payload.after_seconds,
                strict_resume=payload.strict_resume,
                webhook_url=webhook_url,
                idempotency_key=idem,
            )
            get_metrics_registry().inc("harness_runs_created_total", graph_id=payload.graph_id)
            await _dispatch_signals(runtime, run_id=run.run_id, cancel_ids=cancel_ids)
            return run.to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except QueueConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @router.post("/wait", response_model=RunResponse)
    async def create_and_wait_run(
        thread_id: str,
        payload: RunCreateRequest,
        wait_timeout_s: float = Query(default=300.0, ge=0.5, le=3600.0),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        traceparent: str | None = Header(default=None, alias="traceparent"),
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Enqueue a run and block until the worker completes it, returning the final `RunResponse`."""
        effective_user = enforce_tenant_user_id(principal, payload.user_id)
        existing_thr = await runtime.queue_store.get_thread(thread_id)
        if existing_thr is not None:
            assert_owns_resource(principal, existing_thr.user_id, resource_label="thread")
        run_cfg, webhook_url, idem = _prepare_run_create(
            runtime,
            payload,
            idempotency_header=idempotency_key,
            traceparent=traceparent,
        )
        try:
            durability = payload.durability or runtime.settings.default_durability
            run, cancel_ids = await runtime.queue_store.create_run(
                thread_id=thread_id,
                user_id=effective_user,
                graph_id=payload.graph_id,
                input_data=payload.normalized_input(),
                command=payload.normalized_command(),
                config=run_cfg,
                multitask_strategy=payload.multitask_strategy,
                durability=durability,
                if_not_exists=payload.if_not_exists,
                after_seconds=payload.after_seconds,
                strict_resume=payload.strict_resume,
                webhook_url=webhook_url,
                idempotency_key=idem,
            )
            get_metrics_registry().inc("harness_runs_created_total", graph_id=payload.graph_id)
            await _dispatch_signals(runtime, run_id=run.run_id, cancel_ids=cancel_ids)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except QueueConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        finished = await _wait_for_run_terminal(
            runtime,
            run_id=run.run_id,
            thread_id=thread_id,
            timeout_s=wait_timeout_s,
        )
        return finished.to_dict()

    @router.post("/stream")
    async def create_and_stream_run(
        thread_id: str,
        payload: RunCreateRequest,
        request: Request,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        traceparent: str | None = Header(default=None, alias="traceparent"),
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> EventSourceResponse:
        """Create a pending run, wake workers, and stream real-time SSE updates from Redis Pub/Sub."""
        effective_user = enforce_tenant_user_id(principal, payload.user_id)
        existing_thr = await runtime.queue_store.get_thread(thread_id)
        if existing_thr is not None:
            assert_owns_resource(principal, existing_thr.user_id, resource_label="thread")
        run_cfg, webhook_url, idem = _prepare_run_create(
            runtime,
            payload,
            idempotency_header=idempotency_key,
            traceparent=traceparent,
        )
        try:
            durability = payload.durability or runtime.settings.default_durability
            run, cancel_ids = await runtime.queue_store.create_run(
                thread_id=thread_id,
                user_id=effective_user,
                graph_id=payload.graph_id,
                input_data=payload.normalized_input(),
                command=payload.normalized_command(),
                config=run_cfg,
                multitask_strategy=payload.multitask_strategy,
                durability=durability,
                if_not_exists=payload.if_not_exists,
                after_seconds=payload.after_seconds,
                strict_resume=payload.strict_resume,
                webhook_url=webhook_url,
                idempotency_key=idem,
            )
            get_metrics_registry().inc("harness_runs_created_total", graph_id=payload.graph_id)
            await _dispatch_signals(runtime, run_id=run.run_id, cancel_ids=cancel_ids)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except QueueConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        return EventSourceResponse(
            _sse_event_generator(
                request,
                runtime,
                run_id=run.run_id,
                thread_id=thread_id,
                on_disconnect=payload.on_disconnect,
            ),
            headers={
                "X-Run-Id": run.run_id,
                "X-Thread-Id": thread_id,
                "Cache-Control": "no-cache",
            },
        )

    @router.get("", response_model=list[RunResponse])
    async def list_runs(
        thread_id: str,
        limit: int = Query(default=50, ge=1, le=200),
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> list[dict[str, Any]]:
        """List runs for `thread_id` ordered by newest first."""
        existing_thr = await runtime.queue_store.get_thread(thread_id)
        if existing_thr is not None:
            assert_owns_resource(principal, existing_thr.user_id, resource_label="thread")
        runs = await runtime.queue_store.list_runs(thread_id, limit=limit)
        return [r.to_dict() for r in runs]

    @router.get("/{run_id}", response_model=RunResponse)
    async def get_run(
        thread_id: str,
        run_id: str,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Get durable status, fencing token, result, interrupts, or error for a single run."""
        run = await runtime.queue_store.get_run(run_id, thread_id=thread_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown run {run_id!r} on thread {thread_id!r}.",
            )
        assert_owns_resource(principal, run.user_id, resource_label="run")
        return run.to_dict()

    @router.get("/{run_id}/join", response_model=RunResponse)
    async def join_run(
        thread_id: str,
        run_id: str,
        wait_timeout_s: float = Query(default=300.0, ge=0.5, le=3600.0),
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Wait for an existing run to reach a terminal state and return its final `RunResponse`."""
        run = await runtime.queue_store.get_run(run_id, thread_id=thread_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown run {run_id!r} on thread {thread_id!r}.",
            )
        assert_owns_resource(principal, run.user_id, resource_label="run")
        finished = await _wait_for_run_terminal(
            runtime,
            run_id=run_id,
            thread_id=thread_id,
            timeout_s=wait_timeout_s,
        )
        return finished.to_dict()

    @router.get("/{run_id}/stream")
    async def join_run_stream(
        thread_id: str,
        run_id: str,
        request: Request,
        last_event_id_header: str | None = Header(default=None, alias="Last-Event-ID"),
        last_event_id_query: str | None = Query(default=None, alias="last_event_id"),
        on_disconnect: OnDisconnectMode = Query(default="continue"),
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> EventSourceResponse:
        """Join or rejoin a run's SSE stream with `Last-Event-ID` replay support."""
        run = await runtime.queue_store.get_run(run_id, thread_id=thread_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown run {run_id!r} on thread {thread_id!r}.",
            )
        assert_owns_resource(principal, run.user_id, resource_label="run")

        cursor = last_event_id_header if last_event_id_header is not None else last_event_id_query
        return EventSourceResponse(
            _sse_event_generator(
                request,
                runtime,
                run_id=run_id,
                thread_id=thread_id,
                last_event_id=cursor,
                on_disconnect=on_disconnect,
            ),
            headers={
                "X-Run-Id": run_id,
                "X-Thread-Id": thread_id,
                "Cache-Control": "no-cache",
            },
        )

    @router.post(
        "/{run_id}/resume",
        response_model=RunResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def resume_run(
        thread_id: str,
        run_id: str,
        payload: RunResumeRequest,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Enqueue a strictly validated resume run for an interrupted run (HITL / MCP elicitation)."""
        effective_user = enforce_tenant_user_id(principal, payload.user_id)
        existing_thr = await runtime.queue_store.get_thread(thread_id)
        if existing_thr is not None:
            assert_owns_resource(principal, existing_thr.user_id, resource_label="thread")
        try:
            durability = payload.durability or runtime.settings.default_durability
            run_cfg: dict[str, Any] = {"stream_mode": payload.stream_mode}
            if payload.recursion_limit is not None:
                run_cfg["recursion_limit"] = payload.recursion_limit

            cmd: dict[str, Any] = {"resume": payload.resume}
            if payload.update is not None:
                cmd["update"] = payload.update

            resumed, cancel_ids = await runtime.queue_store.create_run(
                thread_id=thread_id,
                user_id=effective_user,
                command=cmd,
                config=run_cfg,
                multitask_strategy=payload.multitask_strategy,
                durability=durability,
                if_not_exists="reject",
                resumed_from_run_id=run_id,
                strict_resume=payload.strict_resume,
            )
            await _dispatch_signals(runtime, run_id=resumed.run_id, cancel_ids=cancel_ids)
            return resumed.to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except QueueConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @router.post("/{run_id}/resume/stream")
    async def resume_and_stream_run(
        thread_id: str,
        run_id: str,
        payload: RunResumeRequest,
        request: Request,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> EventSourceResponse:
        """Enqueue a strictly validated resume run and stream real-time SSE output."""
        effective_user = enforce_tenant_user_id(principal, payload.user_id)
        existing_thr = await runtime.queue_store.get_thread(thread_id)
        if existing_thr is not None:
            assert_owns_resource(principal, existing_thr.user_id, resource_label="thread")
        try:
            durability = payload.durability or runtime.settings.default_durability
            run_cfg: dict[str, Any] = {"stream_mode": payload.stream_mode}
            if payload.recursion_limit is not None:
                run_cfg["recursion_limit"] = payload.recursion_limit

            cmd: dict[str, Any] = {"resume": payload.resume}
            if payload.update is not None:
                cmd["update"] = payload.update

            resumed, cancel_ids = await runtime.queue_store.create_run(
                thread_id=thread_id,
                user_id=effective_user,
                command=cmd,
                config=run_cfg,
                multitask_strategy=payload.multitask_strategy,
                durability=durability,
                if_not_exists="reject",
                resumed_from_run_id=run_id,
                strict_resume=payload.strict_resume,
            )
            await _dispatch_signals(runtime, run_id=resumed.run_id, cancel_ids=cancel_ids)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except QueueConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        return EventSourceResponse(
            _sse_event_generator(
                request,
                runtime,
                run_id=resumed.run_id,
                thread_id=thread_id,
                on_disconnect=payload.on_disconnect,
            ),
            headers={
                "X-Run-Id": resumed.run_id,
                "X-Thread-Id": thread_id,
                "X-Resumed-From-Run-Id": run_id,
                "Cache-Control": "no-cache",
            },
        )

    @router.post("/{run_id}/cancel", response_model=RunResponse)
    async def cancel_run(
        thread_id: str,
        run_id: str,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Cancel a run and cascade cancellation to all non-terminal child subtasks."""
        existing = await runtime.queue_store.get_run(run_id, thread_id=thread_id)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown run {run_id!r} on thread {thread_id!r}.",
            )
        assert_owns_resource(principal, existing.user_id, resource_label="run")
        try:
            run, needs_signal = await runtime.queue_store.request_cancel(
                run_id=run_id,
                thread_id=thread_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

        if needs_signal:
            await runtime.pubsub_broker.publish_control(
                run_id,
                "cancel",
                {"reason": "api_cancel"},
            )
        elif run.status == "cancelled":
            await runtime.pubsub_broker.publish_event(
                run_id,
                "cancelled",
                {"run_id": run_id, "thread_id": thread_id},
            )
            await runtime.pubsub_broker.publish_event(
                run_id,
                "end",
                {"run_id": run_id, "thread_id": thread_id, "status": "cancelled"},
            )
        await runtime.orchestration_manager.cancel_parent_subtasks(
            run_id,
            reason="Parent run cancelled by API request.",
        )
        return run.to_dict()

    @router.get("/{run_id}/subtasks", response_model=list[SubtaskResponse])
    async def list_run_subtasks(
        thread_id: str,
        run_id: str,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> list[dict[str, Any]]:
        """List all durable child subtasks associated with `run_id`."""
        run = await runtime.queue_store.get_run(run_id, thread_id=thread_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown run {run_id!r} on thread {thread_id!r}.",
            )
        assert_owns_resource(principal, run.user_id, resource_label="run")
        subtasks = await runtime.subtask_store.list_subtasks_for_parent(run_id)
        return [st.to_dict() for st in subtasks]

    @router.get("/{run_id}/subtasks/{task_id}", response_model=SubtaskResponse)
    async def get_run_subtask(
        thread_id: str,
        run_id: str,
        task_id: str,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Fetch status and result for a single durable child subtask."""
        run = await runtime.queue_store.get_run(run_id, thread_id=thread_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown run {run_id!r} on thread {thread_id!r}.",
            )
        assert_owns_resource(principal, run.user_id, resource_label="run")
        try:
            st = await runtime.subtask_store.get_subtask(task_id)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if st is None or st.parent_run_id != run_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown subtask {task_id!r} for run {run_id!r}.",
            )
        return st.to_dict()

    @router.post("/{run_id}/subtasks/{task_id}/cancel", response_model=SubtaskResponse)
    async def cancel_run_subtask(
        thread_id: str,
        run_id: str,
        task_id: str,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Cancel a single child subtask and notify its worker if currently running."""
        run = await runtime.queue_store.get_run(run_id, thread_id=thread_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown run {run_id!r} on thread {thread_id!r}.",
            )
        assert_owns_resource(principal, run.user_id, resource_label="run")
        try:
            st = await runtime.subtask_store.get_subtask(task_id)
            if st is None or st.parent_run_id != run_id:
                raise KeyError(f"Unknown subtask {task_id!r} for run {run_id!r}.")
            cancelled, was_running = await runtime.subtask_store.cancel_single_subtask(
                task_id=task_id,
                reason="Cancelled by API request.",
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        if was_running:
            await runtime.pubsub_broker.publish_subtask_control(
                str(cancelled.task_id),
                "cancel",
                {"reason": "api_cancel"},
            )
        await runtime.orchestration_manager.handle_subtask_terminal(cancelled)
        return cancelled.to_dict()

    @router.post("/{run_id}/subtasks/{task_id}/retry", response_model=SubtaskResponse)
    async def retry_run_subtask(
        thread_id: str,
        run_id: str,
        task_id: str,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Re-enqueue a failed, cancelled, or waiting subtask for immediate execution."""
        run = await runtime.queue_store.get_run(run_id, thread_id=thread_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown run {run_id!r} on thread {thread_id!r}.",
            )
        assert_owns_resource(principal, run.user_id, resource_label="run")
        try:
            st = await runtime.subtask_store.get_subtask(task_id)
            if st is None or st.parent_run_id != run_id:
                raise KeyError(f"Unknown subtask {task_id!r} for run {run_id!r}.")
            retried = await runtime.subtask_store.retry_single_subtask(task_id=task_id)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        await runtime.pubsub_broker.publish_wake(str(retried.task_id))
        return retried.to_dict()

    return router
