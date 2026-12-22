"""Token-budgeted long-term memory retrieval and system-prompt context injection."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from harness.core.config import RunContext, extract_run_context
from harness.memory.manager import MemoryManager
from harness.memory.schemas import MemoryRecord
from harness.state import HarnessState


def _format_record_line(rec: MemoryRecord) -> str:
    meta_parts = [rec.category]
    if rec.key:
        meta_parts.append(f"key={rec.key}")
    if rec.tags:
        meta_parts.append(f"tags={','.join(rec.tags)}")
    meta = " | ".join(meta_parts)
    return f"- [{meta}] {rec.content}"


def _extract_latest_human_query(messages: list[AnyMessage] | None) -> str:
    if not messages:
        return ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            content = getattr(msg, "content", "")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return ""


class MemoryContextBuilder:
    """Retrieves scoped long-term memories and formats a bounded prompt section."""

    def __init__(self, manager: MemoryManager) -> None:
        self._manager = manager

    async def build_prompt_block(
        self,
        run_ctx: RunContext,
        *,
        query: str = "",
        agent_name: str = "orchestrator",
        max_chars: int | None = None,
        user_limit: int = 8,
        agent_limit: int = 8,
    ) -> str:
        """Assemble a `<persistent_memory>` Markdown block within `max_chars`.

        Ordering priority:
        1. Pinned User Preferences & Permanent Instructions (always included first).
        2. Query-relevant User Long-Term Memories.
        3. Agent-Scoped Memories for `agent_name`.
        """
        budget = max_chars if max_chars is not None else self._manager.settings.memory_max_context_chars
        actor = agent_name

        # 1. Pinned user preferences & permanent instructions (store-level category filter so they
        #    are never crowded out when a user accumulates >20 other facts/memories)
        pref_records = await self._manager.list_memories(
            run_ctx,
            scope="user",
            actor_agent=actor,
            category="preference",
            limit=user_limit,
        )
        instr_records = await self._manager.list_memories(
            run_ctx,
            scope="user",
            actor_agent=actor,
            category="instruction",
            limit=user_limit,
        )
        pinned_combined: dict[str, MemoryRecord] = {}
        for rec in (*pref_records, *instr_records):
            pinned_combined[rec.memory_id] = rec
        pinned_user = sorted(
            pinned_combined.values(),
            key=lambda r: (r.importance, r.updated_at),
            reverse=True,
        )[:user_limit]
        pinned_ids = {r.memory_id for r in pinned_user}

        # 2. Query-relevant additional user memories (track_access=False avoids per-turn re-embedding)
        relevant_user: list[MemoryRecord] = []
        if query.strip():
            hits = await self._manager.recall(
                run_ctx,
                query=query,
                scopes=("user",),
                actor_agent=actor,
                limit=user_limit,
                track_access=False,
            )
            relevant_user = [h.record for h in hits if h.record.memory_id not in pinned_ids]
        else:
            all_user = await self._manager.list_memories(
                run_ctx,
                scope="user",
                actor_agent=actor,
                limit=max(user_limit * 2, 20),
            )
            relevant_user = [r for r in all_user if r.memory_id not in pinned_ids][:user_limit]

        # 3. Agent-scoped memories (query-ranked when query is given, else top by importance/recency)
        if query.strip():
            agent_hits = await self._manager.recall(
                run_ctx,
                query=query,
                scopes=("agent",),
                actor_agent=actor,
                agent_name=agent_name,
                limit=agent_limit,
                track_access=False,
            )
            agent_records = [h.record for h in agent_hits]
            if not agent_records:
                agent_records = await self._manager.list_memories(
                    run_ctx,
                    scope="agent",
                    actor_agent=actor,
                    agent_name=agent_name,
                    limit=min(4, agent_limit),
                )
        else:
            agent_records = await self._manager.list_memories(
                run_ctx,
                scope="agent",
                actor_agent=actor,
                agent_name=agent_name,
                limit=agent_limit,
            )

        sections: list[tuple[str, list[MemoryRecord]]] = []
        if pinned_user:
            sections.append(("## User Preferences & Permanent Instructions", pinned_user))
        if relevant_user:
            sections.append(("## Relevant User Memory", relevant_user))
        if agent_records:
            sections.append((f"## Agent Memory (`{agent_name}`)", agent_records))

        if not sections:
            return ""

        lines: list[str] = ["<persistent_memory>"]
        used = len(lines[0]) + len("\n</persistent_memory>") + 1

        for heading, recs in sections:
            section_lines: list[str] = []
            heading_cost = len(heading) + 2
            if used + heading_cost >= budget:
                break
            for rec in recs:
                line = _format_record_line(rec)
                cost = len(line) + 1
                if used + heading_cost + cost > budget:
                    break
                section_lines.append(line)
                used += cost
            if section_lines:
                lines.append(heading)
                lines.extend(section_lines)
                used += heading_cost

        if len(lines) == 1:
            return ""
        lines.append("</persistent_memory>")
        return "\n".join(lines)

    async def build_for_state(
        self,
        state: HarnessState | dict[str, Any],
        config: RunnableConfig | dict[str, Any] | None = None,
        *,
        agent_name: str = "orchestrator",
        max_chars: int | None = None,
    ) -> str:
        """Convenience wrapper that extracts `RunContext` and latest query from graph state."""
        run_ctx = _safe_extract_run_ctx(config)
        query = _extract_latest_human_query(state.get("messages"))
        return await self.build_prompt_block(
            run_ctx,
            query=query,
            agent_name=agent_name,
            max_chars=max_chars,
        )


def _safe_extract_run_ctx(config: RunnableConfig | dict[str, Any] | None) -> RunContext:
    if config is not None and isinstance(config, dict) and "configurable" in config:
        try:
            return extract_run_context(config)
        except Exception:
            pass
    return RunContext(
        thread_id="default_thread",
        user_id="default_user",
    )


def inject_memory_into_system_prompt(base_prompt: str, memory_block: str) -> str:
    """Append a non-empty `<persistent_memory>` block to a system prompt cleanly."""
    clean_block = memory_block.strip()
    if not clean_block:
        return base_prompt
    clean_base = base_prompt.rstrip()
    return f"{clean_base}\n\n{clean_block}" if clean_base else clean_block
