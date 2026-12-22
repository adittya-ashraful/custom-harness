"""Scoped Long-Term MemoryManager: User and Agent memory with deduplication & consolidation."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from harness.core.config import RunContext, validate_safe_identifier
from harness.core.events import emit_custom_event
from harness.core.settings import Settings
from harness.memory.schemas import (
    ConsolidationReport,
    MemoryCategory,
    MemoryRecord,
    MemoryScope,
    MemorySearchHit,
    MemoryWriteResult,
    utc_now_iso,
)

_TOKEN_SPLIT_RE = re.compile(r"[\s.,!?;:\-\(\)\[\]\{\}\"'`/\\|@#$%^&*+=<>~।]+")

_NOISE_PHRASES: frozenset[str] = frozenset(
    {
        "ok",
        "okay",
        "yes",
        "no",
        "sure",
        "thanks",
        "thank you",
        "got it",
        "understood",
        "done",
        "hello",
        "hi",
        "hey",
        "bye",
        "good",
        "great",
        "cool",
        "nice",
        "fine",
        "test",
    }
)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _compute_content_hash(text: str) -> str:
    return hashlib.sha256(_normalize_text(text).encode("utf-8")).hexdigest()[:16]


def _tokenize(text: str) -> set[str]:
    """Unicode-aware tokenizer supporting ASCII, Bengali, and other non-Latin scripts."""
    tokens: set[str] = set()
    for part in _TOKEN_SPLIT_RE.split(text.lower()):
        cleaned = part.strip("_")
        if not cleaned:
            continue
        if any(unicodedata.category(ch)[0] in ("L", "N") for ch in cleaned):
            tokens.add(cleaned)
    return tokens


def _jaccard_similarity(left: str, right: str) -> float:
    a = _tokenize(left)
    b = _tokenize(right)
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union)


def _is_noise_content(text: str) -> bool:
    norm = _normalize_text(text)
    if len(norm) < 6:
        return True
    stripped_punct = norm.strip(".!?,;:- ")
    if stripped_punct in _NOISE_PHRASES:
        return True
    if not _tokenize(norm):
        return True
    return False


def _recency_boost(updated_at: str) -> float:
    """Return a small 0.0..0.15 recency boost favoring fresher memories."""
    try:
        dt = datetime.fromisoformat(updated_at)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        age_days = max(0.0, (datetime.now(UTC) - dt).total_seconds() / 86400.0)
        return 0.15 / (1.0 + age_days / 14.0)
    except Exception:
        return 0.0


class _ConsolidatedItem(BaseModel):
    category: MemoryCategory = "fact"
    key: str | None = None
    content: str = Field(min_length=6)
    tags: list[str] = Field(default_factory=list)
    importance: int = Field(default=3, ge=1, le=5)


class _ConsolidatedMemoryList(BaseModel):
    memories: list[_ConsolidatedItem] = Field(default_factory=list)
    summary: str = ""


class MemoryManager:
    """High-level manager for User Long-Term Memory and Agent Memory over `BaseStore`.

    Scopes supported:
    - `"user"`  -> `("memory", "user", user_id)`
    - `"agent"` -> `("memory", "agent", user_id, agent_name)`

    Permission rules:
    - Orchestrator (`actor_agent == "orchestrator"`) can read, write, update, delete,
      and consolidate both `"user"` and `"agent"` scopes.
    - Sub-Agents (`actor_agent != "orchestrator"`) can read `"user"` (read-only) and
      read/write only their own `"agent"` namespace.
    """

    def __init__(
        self,
        store: BaseStore,
        *,
        settings: Settings | None = None,
    ) -> None:
        self._store = store
        self._settings = settings or Settings()

    @property
    def store(self) -> BaseStore:
        return self._store

    @property
    def settings(self) -> Settings:
        return self._settings

    def resolve_namespace(
        self,
        run_ctx: RunContext,
        scope: MemoryScope,
        *,
        agent_name: str = "orchestrator",
    ) -> tuple[str, ...]:
        """Resolve the isolated BaseStore namespace for `scope`."""
        if scope == "user":
            return run_ctx.user_memory_namespace
        if scope == "agent":
            return run_ctx.agent_memory_namespace(agent_name)
        raise ValueError(f"Unsupported memory scope {scope!r}. Only 'user' and 'agent' are supported.")

    def _assert_read_allowed(
        self,
        scope: MemoryScope,
        *,
        actor_agent: str,
        target_agent: str,
    ) -> None:
        if actor_agent == "orchestrator":
            return
        if scope == "user":
            return  # Sub-agents may read user preferences/instructions (read-only)
        if scope == "agent" and target_agent == actor_agent:
            return
        raise PermissionError(
            f"Sub-agent {actor_agent!r} is not allowed to read memory for agent {target_agent!r}."
        )

    def _assert_write_allowed(
        self,
        scope: MemoryScope,
        *,
        actor_agent: str,
        target_agent: str,
    ) -> None:
        if actor_agent == "orchestrator":
            return
        if scope == "agent" and target_agent == actor_agent:
            return
        raise PermissionError(
            f"Sub-agent {actor_agent!r} can only write to its own 'agent' memory scope; "
            f"writing to scope={scope!r} (target={target_agent!r}) is forbidden."
        )

    def _assert_admin_allowed(self, actor_agent: str, action: str) -> None:
        if actor_agent != "orchestrator":
            raise PermissionError(
                f"Sub-agent {actor_agent!r} is not permitted to perform {action!r}; "
                "only the orchestrator may update, delete, or consolidate memories."
            )

    async def _list_namespace_records(
        self,
        namespace: tuple[str, ...],
        *,
        limit: int = 500,
        filter_dict: dict[str, Any] | None = None,
    ) -> list[MemoryRecord]:
        if filter_dict is not None:
            try:
                items = await self._store.asearch(namespace, filter=filter_dict, limit=limit)
            except Exception:
                items = await self._store.asearch(namespace, limit=limit)
        else:
            items = await self._store.asearch(namespace, limit=limit)
        records: list[MemoryRecord] = []
        for item in items:
            if not isinstance(item.value, dict):
                continue
            try:
                records.append(MemoryRecord.from_store_dict(item.value, fallback_id=item.key))
            except Exception:
                continue
        records.sort(key=lambda r: (r.importance, r.updated_at), reverse=True)
        return records

    async def list_memories(
        self,
        run_ctx: RunContext,
        *,
        scope: MemoryScope,
        actor_agent: str = "orchestrator",
        agent_name: str | None = None,
        category: MemoryCategory | None = None,
        limit: int = 100,
    ) -> list[MemoryRecord]:
        """List all memories stored in a given scope."""
        target_agent = agent_name or actor_agent
        self._assert_read_allowed(scope, actor_agent=actor_agent, target_agent=target_agent)
        ns = self.resolve_namespace(run_ctx, scope, agent_name=target_agent)
        filter_dict = {"category": category} if category is not None else None
        records = await self._list_namespace_records(ns, limit=limit, filter_dict=filter_dict)
        if category is not None:
            records = [r for r in records if r.category == category]
        return records[:limit]

    async def save(
        self,
        run_ctx: RunContext,
        *,
        content: str,
        scope: MemoryScope = "user",
        category: MemoryCategory | None = None,
        key: str | None = None,
        tags: Iterable[str] = (),
        importance: int = 3,
        actor_agent: str = "orchestrator",
        agent_name: str | None = None,
    ) -> MemoryWriteResult:
        """Save a memory with noise filtering, exact-hash deduplication, and near-duplicate merging."""
        target_agent = agent_name or actor_agent
        self._assert_write_allowed(scope, actor_agent=actor_agent, target_agent=target_agent)

        clean_content = content.strip()
        if _is_noise_content(clean_content):
            return MemoryWriteResult(
                action="rejected_noise",
                record=None,
                reason="Memory content is empty or too trivial to persist.",
            )

        clean_key: str | None = None
        if key is not None and str(key).strip():
            clean_key = validate_safe_identifier(str(key).strip(), "memory.key")

        resolved_category: MemoryCategory = (
            category
            if category is not None
            else ("preference" if scope == "user" else "agent_knowledge")
        )
        clean_tags = sorted({t.strip().lower() for t in tags if str(t).strip()})
        clamped_importance = max(1, min(5, int(importance)))
        content_hash = _compute_content_hash(clean_content)

        ns = self.resolve_namespace(run_ctx, scope, agent_name=target_agent)
        existing_records = await self._list_namespace_records(ns)

        # 1. Exact duplicate check by content_hash
        for rec in existing_records:
            existing_hash = rec.content_hash or _compute_content_hash(rec.content)
            if existing_hash == content_hash:
                merged_tags = sorted(set(rec.tags) | set(clean_tags))
                if merged_tags != rec.tags or clamped_importance > rec.importance:
                    rec.tags = merged_tags
                    rec.importance = max(rec.importance, clamped_importance)
                    rec.updated_at = utc_now_iso()
                    await self._store.aput(ns, rec.memory_id, rec.to_store_dict())
                return MemoryWriteResult(
                    action="skipped_duplicate",
                    record=rec,
                    reason=f"Identical memory already exists (memory_id={rec.memory_id}).",
                )

        # 2. Match by explicit key OR near-duplicate token similarity -> update in place
        threshold = self._settings.memory_dedup_similarity_threshold
        match_target: MemoryRecord | None = None
        match_reason = ""
        if clean_key is not None:
            for rec in existing_records:
                if rec.key == clean_key:
                    match_target = rec
                    match_reason = f"Updated existing memory with key {clean_key!r}."
                    break

        if match_target is None:
            best_sim = 0.0
            for rec in existing_records:
                sim = _jaccard_similarity(clean_content, rec.content)
                if sim >= threshold and sim > best_sim:
                    best_sim = sim
                    match_target = rec
                    match_reason = (
                        f"Merged near-duplicate memory (similarity={best_sim:.2f} >= {threshold:.2f})."
                    )

        # 2b. Vector semantic deduplication / paraphrase contradiction update when store is indexed
        if match_target is None:
            try:
                sem_items = await self._store.asearch(ns, query=clean_content, limit=5)
            except Exception:
                sem_items = []
            best_vec = 0.0
            for item in sem_items:
                vec_score = float(getattr(item, "score", None) or 0.0)
                if vec_score >= threshold and vec_score > best_vec and isinstance(item.value, dict):
                    try:
                        cand = MemoryRecord.from_store_dict(item.value, fallback_id=item.key)
                    except Exception:
                        continue
                    best_vec = vec_score
                    match_target = cand
                    match_reason = (
                        f"Merged semantically duplicate/updated memory (vector_score={best_vec:.2f} >= {threshold:.2f})."
                    )

        now = utc_now_iso()
        if match_target is not None:
            updated = match_target.model_copy(
                update={
                    "content": clean_content,
                    "category": resolved_category,
                    "key": clean_key or match_target.key,
                    "tags": sorted(set(match_target.tags) | set(clean_tags)),
                    "importance": max(match_target.importance, clamped_importance),
                    "source_agent": actor_agent,
                    "source_thread_id": run_ctx.thread_id,
                    "content_hash": content_hash,
                    "updated_at": now,
                }
            )
            await self._store.aput(ns, updated.memory_id, updated.to_store_dict())
            emit_custom_event(
                "memory_updated",
                {"memory_id": updated.memory_id, "scope": scope, "agent": target_agent},
            )
            return MemoryWriteResult(action="updated", record=updated, reason=match_reason)

        # 3. Create new MemoryRecord
        memory_id = f"mem_{uuid.uuid4().hex[:12]}"
        record = MemoryRecord(
            memory_id=memory_id,
            scope=scope,
            category=resolved_category,
            key=clean_key,
            content=clean_content,
            tags=clean_tags,
            importance=clamped_importance,
            source_agent=actor_agent,
            source_thread_id=run_ctx.thread_id,
            content_hash=content_hash,
            created_at=now,
            updated_at=now,
            access_count=0,
        )
        await self._store.aput(ns, record.memory_id, record.to_store_dict())
        emit_custom_event(
            "memory_saved",
            {"memory_id": record.memory_id, "scope": scope, "agent": target_agent},
        )

        # Enforce memory_max_items_per_scope automatically so unbounded scopes cannot grow forever
        max_items = self._settings.memory_max_items_per_scope
        if len(existing_records) + 1 > max_items:
            all_recs = [*existing_records, record]
            all_recs.sort(
                key=lambda r: (
                    r.category in ("preference", "instruction"),
                    r.importance,
                    r.updated_at,
                ),
                reverse=True,
            )
            for overflow in all_recs[max_items:]:
                if overflow.memory_id != record.memory_id:
                    try:
                        await self._store.adelete(ns, overflow.memory_id)
                    except Exception:
                        pass

        return MemoryWriteResult(
            action="created",
            record=record,
            reason=f"Saved new {scope} memory (memory_id={record.memory_id}).",
        )

    async def recall(
        self,
        run_ctx: RunContext,
        *,
        query: str = "",
        scopes: Iterable[MemoryScope] | None = None,
        category: MemoryCategory | None = None,
        actor_agent: str = "orchestrator",
        agent_name: str | None = None,
        limit: int = 8,
        track_access: bool = False,
    ) -> list[MemorySearchHit]:
        """Retrieve ranked memories using vector similarity (when indexed) + keyword/importance scoring."""
        target_agent = agent_name or actor_agent
        requested_scopes: tuple[MemoryScope, ...] = (
            tuple(scopes) if scopes is not None else ("user", "agent")
        )
        clean_query = query.strip()
        q_tokens = _tokenize(clean_query)

        hits: list[MemorySearchHit] = []
        seen_ids: set[str] = set()

        for scope in requested_scopes:
            self._assert_read_allowed(scope, actor_agent=actor_agent, target_agent=target_agent)
            ns = self.resolve_namespace(run_ctx, scope, agent_name=target_agent)

            # Use semantic query when provided; gracefully fall back to unindexed search if needed
            try:
                raw_items = await self._store.asearch(
                    ns,
                    query=clean_query if clean_query else None,
                    limit=max(limit * 3, 25),
                )
            except Exception:
                raw_items = await self._store.asearch(ns, limit=max(limit * 3, 25))

            for item in raw_items:
                if not isinstance(item.value, dict):
                    continue
                try:
                    rec = MemoryRecord.from_store_dict(item.value, fallback_id=item.key)
                except Exception:
                    continue
                if rec.memory_id in seen_ids:
                    continue
                if category is not None and rec.category != category:
                    continue
                seen_ids.add(rec.memory_id)

                vector_score = float(getattr(item, "score", None) or 0.0)
                text_tokens = _tokenize(
                    " ".join([rec.content, rec.key or "", " ".join(rec.tags), rec.category])
                )
                keyword_score = (
                    len(q_tokens & text_tokens) / len(q_tokens) if q_tokens else 0.0
                )
                substring_bonus = (
                    0.25
                    if clean_query and clean_query.lower() in rec.content.lower()
                    else 0.0
                )
                importance_score = rec.importance / 10.0  # 0.1 .. 0.5
                recency_score = _recency_boost(rec.updated_at)

                # Enforce minimum similarity floor when a query is given so low-signal vector matches drop out
                min_vec = float(getattr(self._settings, "memory_min_recall_score", 0.35))
                if clean_query:
                    has_lexical = keyword_score > 0.0 or substring_bonus > 0.0
                    has_vector = vector_score >= min_vec
                    if not has_lexical and not has_vector:
                        continue

                total_score = round(
                    vector_score + keyword_score + substring_bonus + importance_score + recency_score,
                    4,
                )
                hits.append(MemorySearchHit(record=rec, score=total_score))

        hits.sort(key=lambda h: (h.score, h.record.importance, h.record.updated_at), reverse=True)
        top_hits = hits[:limit]

        if track_access:
            for hit in top_hits:
                rec = hit.record
                ns = self.resolve_namespace(
                    run_ctx,
                    rec.scope,
                    agent_name=target_agent,
                )
                rec.access_count += 1
                stats_ns = ("memory_access_stats", *ns)
                try:
                    # Write access telemetry to a separate unindexed namespace so vector embeddings
                    # on the primary memory record are NEVER re-embedded or deleted and updated_at stays intact.
                    await self._store.aput(
                        stats_ns,
                        rec.memory_id,
                        {
                            "access_count": rec.access_count,
                            "last_accessed_at": utc_now_iso(),
                        },
                        index=False,
                    )
                except Exception:
                    pass

        return top_hits

    async def _find_record(
        self,
        ns: tuple[str, ...],
        memory_id_or_key: str,
    ) -> MemoryRecord | None:
        item = await self._store.aget(ns, memory_id_or_key)
        if item is not None and isinstance(item.value, dict):
            return MemoryRecord.from_store_dict(item.value, fallback_id=item.key)
        for rec in await self._list_namespace_records(ns):
            if rec.memory_id == memory_id_or_key or rec.key == memory_id_or_key:
                return rec
        return None

    async def update(
        self,
        run_ctx: RunContext,
        *,
        memory_id_or_key: str,
        content: str,
        scope: MemoryScope = "user",
        tags: Iterable[str] | None = None,
        importance: int | None = None,
        actor_agent: str = "orchestrator",
        agent_name: str | None = None,
    ) -> MemoryRecord:
        """Update an existing memory by `memory_id` or `key` (orchestrator-only)."""
        self._assert_admin_allowed(actor_agent, "update_memory")
        clean_content = content.strip()
        if _is_noise_content(clean_content):
            raise ValueError("Updated memory content cannot be empty or trivial noise.")

        target_agent = agent_name or actor_agent
        ns = self.resolve_namespace(run_ctx, scope, agent_name=target_agent)
        existing = await self._find_record(ns, memory_id_or_key.strip())
        if existing is None:
            raise KeyError(
                f"Memory {memory_id_or_key!r} not found in scope={scope!r} (agent={target_agent!r})."
            )

        updated = existing.model_copy(
            update={
                "content": clean_content,
                "tags": (
                    sorted({t.strip().lower() for t in tags if str(t).strip()})
                    if tags is not None
                    else existing.tags
                ),
                "importance": (
                    max(1, min(5, int(importance)))
                    if importance is not None
                    else existing.importance
                ),
                "content_hash": _compute_content_hash(clean_content),
                "source_agent": actor_agent,
                "source_thread_id": run_ctx.thread_id,
                "updated_at": utc_now_iso(),
            }
        )
        await self._store.aput(ns, updated.memory_id, updated.to_store_dict())
        emit_custom_event(
            "memory_updated",
            {"memory_id": updated.memory_id, "scope": scope, "agent": target_agent},
        )
        return updated

    async def delete(
        self,
        run_ctx: RunContext,
        *,
        memory_id_or_key: str,
        scope: MemoryScope = "user",
        actor_agent: str = "orchestrator",
        agent_name: str | None = None,
    ) -> bool:
        """Delete a memory by `memory_id` or `key` (orchestrator-only)."""
        self._assert_admin_allowed(actor_agent, "delete_memory")
        target_agent = agent_name or actor_agent
        ns = self.resolve_namespace(run_ctx, scope, agent_name=target_agent)
        existing = await self._find_record(ns, memory_id_or_key.strip())
        if existing is None:
            return False
        await self._store.adelete(ns, existing.memory_id)
        emit_custom_event(
            "memory_deleted",
            {"memory_id": existing.memory_id, "scope": scope, "agent": target_agent},
        )
        return True

    async def consolidate(
        self,
        run_ctx: RunContext,
        *,
        scope: MemoryScope = "user",
        actor_agent: str = "orchestrator",
        agent_name: str | None = None,
        llm: BaseChatModel | None = None,
    ) -> ConsolidationReport:
        """Deduplicate, merge overlapping entries, and prune overflow in a memory scope."""
        self._assert_admin_allowed(actor_agent, "consolidate_memories")
        target_agent = agent_name or actor_agent
        ns = self.resolve_namespace(run_ctx, scope, agent_name=target_agent)
        records = await self._list_namespace_records(ns, limit=1000)
        before_count = len(records)

        if before_count == 0:
            return ConsolidationReport(
                scope=scope,
                agent_name=target_agent if scope == "agent" else None,
                before_count=0,
                after_count=0,
                merged_count=0,
                pruned_count=0,
                summary="No memories to consolidate.",
            )

        # Optional LLM-assisted consolidation pass
        if llm is not None and before_count > 1 and hasattr(llm, "with_structured_output"):
            try:
                extractor = llm.with_structured_output(_ConsolidatedMemoryList)
                items_text = "\n".join(
                    f"- [{r.category} | importance={r.importance} | key={r.key or '-'} | tags={r.tags}] {r.content}"
                    for r in records
                )
                raw = await extractor.ainvoke(
                    [
                        SystemMessage(
                            content=(
                                "Consolidate these long-term memories. Merge duplicates, resolve "
                                "contradictions by keeping the most specific/recent fact, drop "
                                "redundant or trivial items, and preserve every important preference "
                                "or instruction concisely."
                            )
                        ),
                        HumanMessage(content=items_text),
                    ]
                )
                parsed = (
                    raw
                    if isinstance(raw, _ConsolidatedMemoryList)
                    else _ConsolidatedMemoryList.model_validate(raw)
                )
                if parsed.memories:
                    now = utc_now_iso()
                    prepared: list[MemoryRecord] = []
                    for item in parsed.memories[: self._settings.memory_max_items_per_scope]:
                        clean_content = item.content.strip()
                        if _is_noise_content(clean_content):
                            continue
                        clean_key: str | None = None
                        if item.key:
                            raw_k = re.sub(r"[^A-Za-z0-9_-]+", "_", str(item.key).strip()).strip("_-")
                            if raw_k and raw_k[0].isalnum():
                                clean_key = validate_safe_identifier(raw_k[:64], "memory.key")
                        rec = MemoryRecord(
                            memory_id=f"mem_{uuid.uuid4().hex[:12]}",
                            scope=scope,
                            category=item.category,
                            key=clean_key,
                            content=clean_content,
                            tags=sorted({t.strip().lower() for t in item.tags if t.strip()}),
                            importance=item.importance,
                            source_agent=actor_agent,
                            source_thread_id=run_ctx.thread_id,
                            content_hash=_compute_content_hash(clean_content),
                            created_at=now,
                            updated_at=now,
                        )
                        prepared.append(rec)

                    if prepared:
                        # Atomic write-before-delete: persist all new records first, then remove old ones.
                        written_ids: list[str] = []
                        try:
                            for rec in prepared:
                                await self._store.aput(ns, rec.memory_id, rec.to_store_dict())
                                written_ids.append(rec.memory_id)
                        except Exception:
                            for wid in written_ids:
                                try:
                                    await self._store.adelete(ns, wid)
                                except Exception:
                                    pass
                            raise

                        for old in records:
                            await self._store.adelete(ns, old.memory_id)
                        return ConsolidationReport(
                            scope=scope,
                            agent_name=target_agent if scope == "agent" else None,
                            before_count=before_count,
                            after_count=len(prepared),
                            merged_count=max(0, before_count - len(prepared)),
                            pruned_count=0,
                            summary=parsed.summary or f"Consolidated {before_count} -> {len(prepared)} memories.",
                        )
            except Exception:
                # Fall back to deterministic consolidation if LLM call fails
                pass

        # Deterministic pass: keep newest/highest-importance record per hash, key, or high similarity
        ordered = sorted(records, key=lambda r: (r.updated_at, r.importance), reverse=True)
        threshold = self._settings.memory_dedup_similarity_threshold
        kept_records: list[MemoryRecord] = []
        merged_count = 0

        for candidate in ordered:
            dup_of: MemoryRecord | None = None
            cand_hash = candidate.content_hash or _compute_content_hash(candidate.content)
            for existing in kept_records:
                ex_hash = existing.content_hash or _compute_content_hash(existing.content)
                if (
                    cand_hash == ex_hash
                    or (candidate.key and candidate.key == existing.key)
                    or _jaccard_similarity(candidate.content, existing.content) >= threshold
                ):
                    dup_of = existing
                    break

            if dup_of is not None:
                dup_of.tags = sorted(set(dup_of.tags) | set(candidate.tags))
                dup_of.importance = max(dup_of.importance, candidate.importance)
                dup_of.access_count += candidate.access_count
                await self._store.aput(ns, dup_of.memory_id, dup_of.to_store_dict())
                await self._store.adelete(ns, candidate.memory_id)
                merged_count += 1
            else:
                kept_records.append(candidate)

        # Prune lowest-priority overflow beyond memory_max_items_per_scope
        pruned_count = 0
        max_items = self._settings.memory_max_items_per_scope
        if len(kept_records) > max_items:
            kept_records.sort(
                key=lambda r: (r.importance, r.access_count, r.updated_at),
                reverse=True,
            )
            to_prune = kept_records[max_items:]
            kept_records = kept_records[:max_items]
            for old in to_prune:
                await self._store.adelete(ns, old.memory_id)
                pruned_count += 1

        return ConsolidationReport(
            scope=scope,
            agent_name=target_agent if scope == "agent" else None,
            before_count=before_count,
            after_count=len(kept_records),
            merged_count=merged_count,
            pruned_count=pruned_count,
            summary=(
                f"Consolidated {scope} memory: {before_count} -> {len(kept_records)} "
                f"(merged={merged_count}, pruned={pruned_count})."
            ),
        )

    async def auto_extract_from_turn(
        self,
        run_ctx: RunContext,
        *,
        user_message: str,
        assistant_message: str = "",
        llm: BaseChatModel | None = None,
    ) -> list[MemoryWriteResult]:
        """Extract durable user preferences/instructions automatically from a completed turn."""
        del assistant_message
        text = user_message.strip()
        if not text or _is_noise_content(text):
            return []

        results: list[MemoryWriteResult] = []
        if llm is not None and hasattr(llm, "with_structured_output"):
            try:
                extractor = llm.with_structured_output(_ConsolidatedMemoryList)
                raw = await extractor.ainvoke(
                    [
                        SystemMessage(
                            content=(
                                "Extract ONLY durable user preferences, permanent instructions, "
                                "or standing constraints from the user message. Return an empty "
                                "list for transient questions or chitchat."
                            )
                        ),
                        HumanMessage(content=text),
                    ]
                )
                parsed = (
                    raw
                    if isinstance(raw, _ConsolidatedMemoryList)
                    else _ConsolidatedMemoryList.model_validate(raw)
                )
                for item in parsed.memories[:3]:
                    res = await self.save(
                        run_ctx,
                        content=item.content,
                        scope="user",
                        category=item.category,
                        key=item.key,
                        tags=item.tags,
                        importance=item.importance,
                        actor_agent="orchestrator",
                    )
                    results.append(res)
                return results
            except Exception:
                pass

        # Fast zero-LLM deterministic cue extraction for explicit user instructions/preferences
        lower = text.lower()
        cues = (
            "always ",
            "never ",
            "please remember",
            "remember that",
            "i prefer ",
            "my preference",
            "from now on",
            "সবসময়",
            "মনে রাখো",
            "মনে রেখো",
        )
        if any(cue in lower for cue in cues):
            res = await self.save(
                run_ctx,
                content=text[:500],
                scope="user",
                category="preference",
                tags=["auto_extracted"],
                importance=4,
                actor_agent="orchestrator",
            )
            results.append(res)
        return results

    async def delete_all_for_user(
        self,
        run_ctx: RunContext,
        *,
        agent_names: Iterable[str] = ("orchestrator", "researcher", "general-purpose", "sql_agent"),
    ) -> int:
        """GDPR full erasure: delete all user-scoped and user-isolated agent memories."""
        deleted = 0
        user_ns = run_ctx.user_memory_namespace
        for rec in await self._list_namespace_records(user_ns, limit=2000):
            await self._store.adelete(user_ns, rec.memory_id)
            deleted += 1

        for agent_name in agent_names:
            try:
                agent_ns = run_ctx.agent_memory_namespace(agent_name)
            except Exception:
                continue
            for rec in await self._list_namespace_records(agent_ns, limit=2000):
                await self._store.adelete(agent_ns, rec.memory_id)
                deleted += 1

        emit_custom_event(
            "memory_user_erased",
            {"user_id": run_ctx.user_id, "deleted_count": deleted},
        )
        return deleted
