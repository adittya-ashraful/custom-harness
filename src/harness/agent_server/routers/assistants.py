"""FastAPI router and registry for named assistant (`graph_id`) configurations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from harness.agent_server.auth import AuthPrincipal, require_admin, require_auth
from harness.agent_server.runtime import AgentServerRuntime
from harness.agent_server.schemas import AssistantCreateRequest, AssistantResponse
from harness.core.config import validate_safe_identifier
from harness.core.settings import ConfigurationError


@dataclass(slots=True)
class AssistantSpec:
    """Named graph/assistant configuration selectable via `graph_id`."""

    graph_id: str
    name: str
    description: str = ""
    system_prompt: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    builtin: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "description": self.description,
            "system_prompt": self.system_prompt,
            "config": dict(self.config),
            "metadata": dict(self.metadata),
            "builtin": self.builtin,
        }


class AssistantRegistry:
    """In-memory registry of selectable `graph_id` assistant definitions."""

    def __init__(self) -> None:
        self._items: dict[str, AssistantSpec] = {
            "orchestrator": AssistantSpec(
                graph_id="orchestrator",
                name="Multi-Agent Orchestrator",
                description="Default multi-agent supervisor graph with VFS, memory, MCP, and sub-agents.",
                builtin=True,
            )
        }

    def list(self) -> list[AssistantSpec]:
        return list(self._items.values())

    def get(self, graph_id: str) -> AssistantSpec | None:
        return self._items.get(graph_id)

    def register(self, spec: AssistantSpec) -> AssistantSpec:
        validate_safe_identifier(spec.graph_id, "graph_id")
        self._items[spec.graph_id] = spec
        return spec

    def delete(self, graph_id: str) -> bool:
        existing = self._items.get(graph_id)
        if existing is None:
            return False
        if existing.builtin:
            raise ValueError(f"Cannot delete built-in assistant {graph_id!r}.")
        self._items.pop(graph_id, None)
        return True


def _default_get_runtime(request: Request) -> AgentServerRuntime:
    runtime = getattr(request.app.state, "runtime", None)
    if isinstance(runtime, AgentServerRuntime):
        return runtime
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="AgentServerRuntime is not initialized on app.state.",
    )


def create_assistants_router(
    *,
    get_runtime: Callable[[Request], AgentServerRuntime] | None = None,
    prefix: str = "/api/v1/assistants",
    tags: list[str] | None = None,
) -> APIRouter:
    """Create `/api/v1/assistants` router for managing named `graph_id` assistant configs."""
    resolver = get_runtime or _default_get_runtime
    router = APIRouter(prefix=prefix, tags=tags or ["assistants"])

    @router.get("", response_model=list[AssistantResponse])
    async def list_assistants(
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> list[dict[str, Any]]:
        del principal
        return [a.to_dict() for a in runtime.assistant_registry.list()]

    @router.post("", response_model=AssistantResponse, status_code=status.HTTP_201_CREATED)
    async def create_assistant(
        payload: AssistantCreateRequest,
        principal: AuthPrincipal = Depends(require_admin),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        del principal
        try:
            spec = AssistantSpec(
                graph_id=payload.graph_id,
                name=payload.name or payload.graph_id,
                description=payload.description,
                system_prompt=payload.system_prompt,
                config=dict(payload.config),
                metadata=dict(payload.metadata),
                builtin=False,
            )
            saved = runtime.assistant_registry.register(spec)
            return saved.to_dict()
        except ConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @router.get("/{graph_id}", response_model=AssistantResponse)
    async def get_assistant(
        graph_id: str,
        principal: AuthPrincipal = Depends(require_auth),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        del principal
        spec = runtime.assistant_registry.get(graph_id)
        if spec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown assistant {graph_id!r}.",
            )
        return spec.to_dict()

    @router.delete("/{graph_id}")
    async def delete_assistant(
        graph_id: str,
        principal: AuthPrincipal = Depends(require_admin),
        runtime: AgentServerRuntime = Depends(resolver),
    ) -> dict[str, Any]:
        del principal
        try:
            removed = runtime.assistant_registry.delete(graph_id)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if not removed:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown assistant {graph_id!r}.",
            )
        return {"deleted": True, "graph_id": graph_id}

    return router
