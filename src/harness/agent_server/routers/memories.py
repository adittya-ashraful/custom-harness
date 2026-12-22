"""FastAPI router for Persistent Memory REST CRUD, semantic search, and GDPR erasure."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field

from harness.agent_server.auth import (
    AuthPrincipal,
    enforce_tenant_user_id,
    require_auth,
)
from harness.agent_server.runtime import AgentServerRuntime
from harness.core.config import RunContext
from harness.memory.schemas import MemoryCategory, MemoryScope


class MemoryCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = "default_user"
    thread_id: str = "api_memory"
    content: str = Field(min_length=1)
    scope: MemoryScope = "user"
    agent_name: str = "orchestrator"
    category: MemoryCategory | None = None
    key: str | None = None
    tags: list[str] = Field(default_factory=list)
    importance: int = Field(default=3, ge=1, le=5)


class MemoryUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = "default_user"
    thread_id: str = "api_memory"
    content: str = Field(min_length=1)
    scope: MemoryScope = "user"
    agent_name: str = "orchestrator"
    tags: list[str] | None = None
    importance: int | None = Field(default=None, ge=1, le=5)


class MemorySearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = "default_user"
    query: str = ""
    scopes: list[MemoryScope] = Field(default_factory=lambda: ["user", "agent"])
    agent_name: str = "orchestrator"
    category: MemoryCategory | None = None
    limit: int = Field(default=8, ge=1, le=100)


def _default_get_runtime(request: Request) -> AgentServerRuntime:
    runtime = getattr(request.app.state, "runtime", None)
    if isinstance(runtime, AgentServerRuntime):
        return runtime
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="AgentServerRuntime is not initialized on app.state.",
    )


def create_memories_router(
    *,
    get_runtime: Callable[[Request], AgentServerRuntime] | None = None,
    prefix: str = "/api/v1/memories",
    tags: list[str] | None = None,
) -> APIRouter:
    """Build `/api/v1/memories` router for persistent memory CRUD, search, and GDPR deletion."""
    resolver = get_runtime or _default_get_runtime
    router = APIRouter(prefix=prefix, tags=tags or ["memories"])

    @router.get("")
    async def list_memories(
        user_id: str = Query(default="default_user"),
        scope: MemoryScope = Query(default="user"),
        agent_name: str = Query(default="orchestrator"),
        category: MemoryCategory | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """List memories in `scope` for the authenticated user."""
        eff_user = enforce_tenant_user_id(principal, user_id)
        run_ctx = RunContext(thread_id="api_memory", user_id=eff_user)
        records = await runtime.memory_manager.list_memories(
            run_ctx,
            scope=scope,
            actor_agent="orchestrator",
            agent_name=agent_name,
            category=category,
            limit=limit,
        )
        return {
            "user_id": eff_user,
            "scope": scope,
            "count": len(records),
            "memories": [r.to_store_dict() for r in records],
        }

    @router.post("/search")
    async def search_memories(
        payload: MemorySearchRequest,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Search persistent memories using semantic + keyword scoring."""
        eff_user = enforce_tenant_user_id(principal, payload.user_id)
        run_ctx = RunContext(thread_id="api_memory", user_id=eff_user)
        hits = await runtime.memory_manager.recall(
            run_ctx,
            query=payload.query,
            scopes=tuple(payload.scopes),
            category=payload.category,
            actor_agent="orchestrator",
            agent_name=payload.agent_name,
            limit=payload.limit,
            track_access=False,
        )
        return {
            "user_id": eff_user,
            "count": len(hits),
            "hits": [
                {"score": h.score, "memory": h.record.to_store_dict()}
                for h in hits
            ],
        }

    @router.post("", status_code=status.HTTP_201_CREATED)
    async def create_memory(
        payload: MemoryCreateRequest,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Save or deduplicate-merge a persistent memory."""
        eff_user = enforce_tenant_user_id(principal, payload.user_id)
        run_ctx = RunContext(thread_id=payload.thread_id, user_id=eff_user)
        res = await runtime.memory_manager.save(
            run_ctx,
            content=payload.content,
            scope=payload.scope,
            category=payload.category,
            key=payload.key,
            tags=payload.tags,
            importance=payload.importance,
            actor_agent="orchestrator",
            agent_name=payload.agent_name,
        )
        return {
            "action": res.action,
            "reason": res.reason,
            "memory": res.record.to_store_dict() if res.record is not None else None,
        }

    @router.put("/{memory_id}")
    async def update_memory(
        memory_id: str,
        payload: MemoryUpdateRequest,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Update an existing memory by `memory_id` or `key`."""
        eff_user = enforce_tenant_user_id(principal, payload.user_id)
        run_ctx = RunContext(thread_id=payload.thread_id, user_id=eff_user)
        try:
            rec = await runtime.memory_manager.update(
                run_ctx,
                memory_id_or_key=memory_id,
                content=payload.content,
                scope=payload.scope,
                tags=payload.tags,
                importance=payload.importance,
                actor_agent="orchestrator",
                agent_name=payload.agent_name,
            )
            return {"action": "updated", "memory": rec.to_store_dict()}
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @router.delete("/{memory_id}")
    async def delete_memory(
        memory_id: str,
        user_id: str = Query(default="default_user"),
        scope: MemoryScope = Query(default="user"),
        agent_name: str = Query(default="orchestrator"),
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """Delete a single memory by `memory_id` or `key`."""
        eff_user = enforce_tenant_user_id(principal, user_id)
        run_ctx = RunContext(thread_id="api_memory", user_id=eff_user)
        deleted = await runtime.memory_manager.delete(
            run_ctx,
            memory_id_or_key=memory_id,
            scope=scope,
            actor_agent="orchestrator",
            agent_name=agent_name,
        )
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Memory {memory_id!r} not found.",
            )
        return {"deleted": True, "memory_id": memory_id}

    @router.delete("")
    async def erase_all_user_memories(
        user_id: str = Query(default="default_user"),
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        """GDPR erasure: delete all user and agent memories for the authenticated `user_id`."""
        eff_user = enforce_tenant_user_id(principal, user_id)
        run_ctx = RunContext(thread_id="api_memory", user_id=eff_user)
        agent_names = ("orchestrator", *runtime.subagent_registry.names())
        deleted_count = await runtime.memory_manager.delete_all_for_user(
            run_ctx,
            agent_names=agent_names,
        )
        return {"erased": True, "user_id": eff_user, "deleted_count": deleted_count}

    return router
