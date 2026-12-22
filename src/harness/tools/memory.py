"""Memory tool schemas and context-aware async executors integrated with ToolRegistry."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from harness.core.config import RunContext
from harness.filesystem.base import VFSSession
from harness.memory.manager import MemoryManager
from harness.memory.schemas import MemoryCategory, MemoryScope
from harness.memory.store import get_store
from harness.tools.registry import ToolContext, ToolOutcome


class SaveMemoryInput(BaseModel):
    """Arguments for persisting a long-term user or agent memory."""

    content: str = Field(
        min_length=6,
        description=(
            "Concise, self-contained fact, preference, permanent instruction, or learned pattern "
            "worth remembering across conversations. Avoid trivial or ephemeral remarks."
        ),
    )
    scope: MemoryScope = Field(
        default="user",
        description=(
            "'user' for user preferences and permanent instructions (orchestrator write), "
            "or 'agent' for agent-specific learned heuristics and patterns."
        ),
    )
    category: MemoryCategory | None = Field(
        default=None,
        description=(
            "Optional category: 'preference', 'instruction', 'fact', 'agent_knowledge', or 'episodic'."
        ),
    )
    key: str | None = Field(
        default=None,
        description=(
            "Optional stable identifier (e.g. 'response_style', 'sql_date_rule') so future saves "
            "with the same key update this memory in place instead of creating duplicates."
        ),
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Optional short lowercase tags for retrieval filtering.",
    )
    importance: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Priority from 1 (low) to 5 (critical permanent instruction).",
    )
    agent_name: str | None = Field(
        default=None,
        description=(
            "Optional target agent name when scope='agent' (orchestrator may specify another "
            "agent; sub-agents are restricted to their own agent name)."
        ),
    )


class RecallMemoryInput(BaseModel):
    """Arguments for retrieving relevant long-term memories."""

    query: str = Field(
        default="",
        description="Natural-language query or keywords to search across long-term memory.",
    )
    scopes: list[MemoryScope] | None = Field(
        default=None,
        description="Optional list of scopes to search: ['user'], ['agent'], or ['user', 'agent'].",
    )
    category: MemoryCategory | None = Field(
        default=None,
        description="Optional category filter.",
    )
    limit: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Maximum number of ranked memories to return.",
    )
    agent_name: str | None = Field(
        default=None,
        description="Optional target agent name when querying scope='agent'.",
    )


class UpdateMemoryInput(BaseModel):
    """Arguments for updating an existing memory (orchestrator-only)."""

    memory_id_or_key: str = Field(
        min_length=1,
        description="Exact memory_id (e.g. 'mem_...') or key of the memory to update.",
    )
    content: str = Field(
        min_length=6,
        description="Replacement memory text.",
    )
    scope: MemoryScope = Field(
        default="user",
        description="Memory scope ('user' or 'agent').",
    )
    tags: list[str] | None = Field(
        default=None,
        description="Optional replacement tags list.",
    )
    importance: int | None = Field(
        default=None,
        ge=1,
        le=5,
        description="Optional updated importance (1-5).",
    )
    agent_name: str | None = Field(
        default=None,
        description="Optional target agent name when scope='agent'.",
    )


class DeleteMemoryInput(BaseModel):
    """Arguments for deleting an outdated or incorrect memory (orchestrator-only)."""

    memory_id_or_key: str = Field(
        min_length=1,
        description="Exact memory_id or key of the memory to delete.",
    )
    scope: MemoryScope = Field(
        default="user",
        description="Memory scope ('user' or 'agent').",
    )
    agent_name: str | None = Field(
        default=None,
        description="Optional target agent name when scope='agent'.",
    )


class ConsolidateMemoriesInput(BaseModel):
    """Arguments for deduplicating and consolidating a memory scope (orchestrator-only)."""

    scope: MemoryScope = Field(
        default="user",
        description="Memory scope to consolidate ('user' or 'agent').",
    )
    agent_name: str | None = Field(
        default=None,
        description="Optional target agent name when scope='agent'.",
    )


@tool("save_memory", args_schema=SaveMemoryInput)
def save_memory_tool(
    content: str,
    scope: MemoryScope = "user",
    category: MemoryCategory | None = None,
    key: str | None = None,
    tags: list[str] | None = None,
    importance: int = 3,
    agent_name: str | None = None,
) -> str:
    """Save or update a persistent long-term memory (automatically deduplicated)."""
    del category, key, tags, importance, agent_name
    return f"{scope}:{content}"


@tool("recall_memory", args_schema=RecallMemoryInput)
def recall_memory_tool(
    query: str = "",
    scopes: list[MemoryScope] | None = None,
    category: MemoryCategory | None = None,
    limit: int = 8,
    agent_name: str | None = None,
) -> str:
    """Search and retrieve relevant long-term user and agent memories."""
    del scopes, category, limit, agent_name
    return query


@tool("update_memory", args_schema=UpdateMemoryInput)
def update_memory_tool(
    memory_id_or_key: str,
    content: str,
    scope: MemoryScope = "user",
    tags: list[str] | None = None,
    importance: int | None = None,
    agent_name: str | None = None,
) -> str:
    """Update an existing long-term memory by memory_id or key (orchestrator-only)."""
    del content, scope, tags, importance, agent_name
    return memory_id_or_key


@tool("delete_memory", args_schema=DeleteMemoryInput)
def delete_memory_tool(
    memory_id_or_key: str,
    scope: MemoryScope = "user",
    agent_name: str | None = None,
) -> str:
    """Delete an outdated or incorrect long-term memory (orchestrator-only)."""
    del scope, agent_name
    return memory_id_or_key


@tool("consolidate_memories", args_schema=ConsolidateMemoriesInput)
def consolidate_memories_tool(
    scope: MemoryScope = "user",
    agent_name: str | None = None,
) -> str:
    """Merge duplicates and prune stale entries in a memory scope (orchestrator-only)."""
    del agent_name
    return scope


def get_orchestrator_memory_tools() -> list[BaseTool]:
    """Return all 5 memory tools for the orchestrator agent."""
    return [
        save_memory_tool,
        recall_memory_tool,
        update_memory_tool,
        delete_memory_tool,
        consolidate_memories_tool,
    ]


def get_worker_memory_tools() -> list[BaseTool]:
    """Return the restricted memory tools permitted for sub-agent workers."""
    return [
        save_memory_tool,
        recall_memory_tool,
    ]


def _resolve_memory_deps(ctx: ToolContext) -> tuple[MemoryManager, RunContext, str]:
    manager = ctx.memory_manager
    if manager is None:
        manager = MemoryManager(get_store(), settings=ctx.settings)
    run_ctx = ctx.run_ctx or RunContext(
        thread_id="default_thread",
        user_id="default_user",
    )
    actor = (ctx.agent_name or "orchestrator").strip() or "orchestrator"
    return manager, run_ctx, actor


async def execute_save_memory(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> ToolOutcome:
    """Executor for `save_memory`."""
    del session
    manager, run_ctx, actor = _resolve_memory_deps(ctx)
    default_scope: MemoryScope = "user" if actor == "orchestrator" else "agent"
    scope: MemoryScope = args.get("scope") or default_scope

    result = await manager.save(
        run_ctx,
        content=str(args.get("content") or ""),
        scope=scope,
        category=args.get("category"),
        key=args.get("key"),
        tags=args.get("tags") or [],
        importance=int(args.get("importance", 3)),
        actor_agent=actor,
        agent_name=args.get("agent_name"),
    )
    payload: dict[str, Any] = {
        "action": result.action,
        "reason": result.reason,
    }
    if result.record is not None:
        payload["memory_id"] = result.record.memory_id
        payload["scope"] = result.record.scope
        payload["category"] = result.record.category
        payload["key"] = result.record.key
    return ToolOutcome(content=json.dumps(payload))


async def execute_recall_memory(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> ToolOutcome:
    """Executor for `recall_memory`."""
    del session
    manager, run_ctx, actor = _resolve_memory_deps(ctx)
    hits = await manager.recall(
        run_ctx,
        query=str(args.get("query") or ""),
        scopes=args.get("scopes"),
        category=args.get("category"),
        actor_agent=actor,
        agent_name=args.get("agent_name"),
        limit=int(args.get("limit", 8)),
    )
    items = [
        {
            "memory_id": h.record.memory_id,
            "scope": h.record.scope,
            "category": h.record.category,
            "key": h.record.key,
            "content": h.record.content,
            "tags": h.record.tags,
            "importance": h.record.importance,
            "score": h.score,
        }
        for h in hits
    ]
    return ToolOutcome(content=json.dumps({"count": len(items), "memories": items}))


async def execute_update_memory(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> ToolOutcome:
    """Executor for `update_memory`."""
    del session
    manager, run_ctx, actor = _resolve_memory_deps(ctx)
    updated = await manager.update(
        run_ctx,
        memory_id_or_key=str(args.get("memory_id_or_key") or ""),
        content=str(args.get("content") or ""),
        scope=args.get("scope") or "user",
        tags=args.get("tags"),
        importance=args.get("importance"),
        actor_agent=actor,
        agent_name=args.get("agent_name"),
    )
    return ToolOutcome(
        content=json.dumps(
            {
                "action": "updated",
                "memory_id": updated.memory_id,
                "scope": updated.scope,
                "key": updated.key,
                "content": updated.content,
            }
        )
    )


async def execute_delete_memory(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> ToolOutcome:
    """Executor for `delete_memory`."""
    del session
    manager, run_ctx, actor = _resolve_memory_deps(ctx)
    deleted = await manager.delete(
        run_ctx,
        memory_id_or_key=str(args.get("memory_id_or_key") or ""),
        scope=args.get("scope") or "user",
        actor_agent=actor,
        agent_name=args.get("agent_name"),
    )
    return ToolOutcome(
        content=json.dumps(
            {
                "action": "deleted" if deleted else "not_found",
                "memory_id_or_key": str(args.get("memory_id_or_key") or ""),
                "scope": args.get("scope") or "user",
            }
        )
    )


async def execute_consolidate_memories(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> ToolOutcome:
    """Executor for `consolidate_memories`."""
    del session
    manager, run_ctx, actor = _resolve_memory_deps(ctx)
    report = await manager.consolidate(
        run_ctx,
        scope=args.get("scope") or "user",
        actor_agent=actor,
        agent_name=args.get("agent_name"),
    )
    return ToolOutcome(content=report.model_dump_json())
