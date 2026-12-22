"""FastAPI router and zero-dependency scheduler parser for durable recurring crons."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from harness.agent_server.auth import (
    AuthPrincipal,
    assert_owns_resource,
    enforce_tenant_user_id,
    require_auth,
)
from harness.agent_server.queue.models import utc_now
from harness.agent_server.runtime import AgentServerRuntime
from harness.agent_server.schemas import CronCreateRequest, CronResponse, RunResponse
from harness.core.settings import ConfigurationError
from harness.mcp.auth import validate_mcp_url_ssrf

_EVERY_RE = re.compile(r"^@every\s+(\d+)\s*([smhd])$", re.IGNORECASE)


def _parse_cron_field(expr: str, low: int, high: int) -> set[int]:
    out: set[int] = set()
    for part in expr.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"Empty cron field segment in {expr!r}.")
        step = 1
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                raise ValueError(f"Cron step must be > 0 in {expr!r}.")
        else:
            base = part
        if base == "*":
            start, end = low, high
        elif "-" in base:
            s_a, s_b = base.split("-", 1)
            start, end = int(s_a), int(s_b)
        else:
            val = int(base)
            start, end = val, val
        if start < low or end > high or start > end:
            raise ValueError(f"Cron value out of range [{low}, {high}] in {expr!r}.")
        for v in range(start, end + 1, step):
            out.add(v)
    return out


def compute_next_cron_run(schedule: str, after: datetime | None = None) -> datetime:
    """Compute the next UTC execution timestamp for a cron expression or `@every` shortcut."""
    base = (after or utc_now()).astimezone(UTC)
    s = schedule.strip()
    if not s:
        raise ValueError("Cron schedule cannot be empty.")

    m = _EVERY_RE.match(s)
    if m:
        amount = int(m.group(1))
        unit = m.group(2).lower()
        if amount <= 0:
            raise ValueError("@every interval must be > 0.")
        delta_map = {
            "s": timedelta(seconds=amount),
            "m": timedelta(minutes=amount),
            "h": timedelta(hours=amount),
            "d": timedelta(days=amount),
        }
        return base + delta_map[unit]

    shortcuts = {
        "@hourly": "0 * * * *",
        "@daily": "0 0 * * *",
        "@weekly": "0 0 * * 0",
    }
    expr = shortcuts.get(s.lower(), s)
    fields = expr.split()
    if len(fields) != 5:
        raise ValueError(
            f"Unsupported cron schedule {schedule!r}. Use 5-field cron (`m h dom mon dow`), "
            "`@every <N>s|m|h|d`, `@hourly`, `@daily`, or `@weekly`."
        )

    minutes = _parse_cron_field(fields[0], 0, 59)
    hours = _parse_cron_field(fields[1], 0, 23)
    doms = _parse_cron_field(fields[2], 1, 31)
    months = _parse_cron_field(fields[3], 1, 12)
    # Cron weekday: 0=Sunday..6=Saturday (also accept 7 as Sunday)
    raw_dows = _parse_cron_field(fields[4].replace("7", "0"), 0, 6)

    cand = (base + timedelta(minutes=1)).replace(second=0, microsecond=0)
    # Search up to 366 days ahead
    max_iters = 366 * 24 * 60
    for _ in range(max_iters):
        # Python weekday(): Monday=0..Sunday=6 -> cron weekday: Sunday=0..Saturday=6
        cron_dow = (cand.weekday() + 1) % 7
        if (
            cand.month in months
            and cand.day in doms
            and cron_dow in raw_dows
            and cand.hour in hours
            and cand.minute in minutes
        ):
            return cand
        cand += timedelta(minutes=1)
    raise ValueError(f"Could not resolve next trigger time for cron schedule {schedule!r}.")


def _default_get_runtime(request: Request) -> AgentServerRuntime:
    runtime = getattr(request.app.state, "runtime", None)
    if isinstance(runtime, AgentServerRuntime):
        return runtime
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="AgentServerRuntime is not initialized on app.state.",
    )


def create_crons_router(
    *,
    get_runtime: Callable[[Request], AgentServerRuntime] | None = None,
    prefix: str = "/api/v1/crons",
    tags: list[str] | None = None,
) -> APIRouter:
    """Create `/api/v1/crons` router for durable scheduled agent runs."""
    resolver = get_runtime or _default_get_runtime
    router = APIRouter(prefix=prefix, tags=tags or ["crons"])

    @router.post("", response_model=CronResponse, status_code=status.HTTP_201_CREATED)
    async def create_cron(
        payload: CronCreateRequest,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        effective_user = enforce_tenant_user_id(principal, payload.user_id)
        if payload.webhook_url:
            try:
                validate_mcp_url_ssrf(
                    payload.webhook_url,
                    allow_private=runtime.settings.mcp_allow_private_urls,
                )
            except (PermissionError, ConfigurationError) as exc:
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        try:
            next_run = compute_next_cron_run(payload.schedule)
            rec = await runtime.queue_store.create_cron(
                schedule=payload.schedule,
                user_id=effective_user,
                thread_id=payload.thread_id,
                graph_id=payload.graph_id,
                input_data=payload.normalized_input(),
                config=dict(payload.config),
                webhook_url=payload.webhook_url,
                next_run_at=next_run,
            )
            return rec.to_dict()
        except (ValueError, ConfigurationError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @router.get("", response_model=list[CronResponse])
    async def list_crons(
        user_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=200),
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> list[dict[str, Any]]:
        effective_user = (
            enforce_tenant_user_id(principal, user_id)
            if (principal.authenticated and not principal.is_admin and principal.user_id)
            else user_id
        )
        crons = await runtime.queue_store.list_crons(user_id=effective_user, limit=limit)
        return [c.to_dict() for c in crons]

    @router.get("/{cron_id}", response_model=CronResponse)
    async def get_cron(
        cron_id: str,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        rec = await runtime.queue_store.get_cron(cron_id)
        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown cron {cron_id!r}.",
            )
        assert_owns_resource(principal, rec.user_id, resource_label="cron")
        return rec.to_dict()

    @router.delete("/{cron_id}")
    async def delete_cron(
        cron_id: str,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        rec = await runtime.queue_store.get_cron(cron_id)
        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown cron {cron_id!r}.",
            )
        assert_owns_resource(principal, rec.user_id, resource_label="cron")
        await runtime.queue_store.delete_cron(cron_id)
        return {"deleted": True, "cron_id": cron_id}

    @router.post("/{cron_id}/trigger", response_model=RunResponse, status_code=status.HTTP_201_CREATED)
    async def trigger_cron_now(
        cron_id: str,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Manually enqueue an immediate run for an existing cron definition."""
        rec = await runtime.queue_store.get_cron(cron_id)
        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown cron {cron_id!r}.",
            )
        assert_owns_resource(principal, rec.user_id, resource_label="cron")
        target_thread = rec.thread_id or f"cron_{rec.cron_id}"
        run, _ = await runtime.queue_store.create_run(
            thread_id=target_thread,
            user_id=rec.user_id,
            graph_id=rec.graph_id,
            input_data=dict(rec.input),
            config={**dict(rec.config), "cron_id": rec.cron_id},
            webhook_url=rec.webhook_url,
            if_not_exists="create",
        )
        await runtime.pubsub_broker.publish_wake(run.run_id)
        return run.to_dict()

    return router
