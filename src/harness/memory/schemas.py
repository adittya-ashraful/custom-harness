"""Memory record schemas, scope definitions, and operation result models."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

MemoryScope = Literal["user", "agent"]

MemoryCategory = Literal[
    "preference",
    "instruction",
    "fact",
    "agent_knowledge",
    "episodic",
]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


class MemoryRecord(BaseModel):
    """Structured long-term memory item stored in a LangGraph BaseStore."""

    memory_id: str = Field(min_length=1)
    scope: MemoryScope
    category: MemoryCategory = "fact"
    key: str | None = None
    content: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    importance: int = Field(default=3, ge=1, le=5)
    source_agent: str = "orchestrator"
    source_thread_id: str = "default_thread"
    content_hash: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    access_count: int = Field(default=0, ge=0)

    def to_store_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary suitable for LangGraph BaseStore."""
        return self.model_dump(mode="json")

    @classmethod
    def from_store_dict(cls, data: dict[str, Any], *, fallback_id: str = "") -> MemoryRecord:
        """Deserialize a BaseStore item dictionary into a `MemoryRecord`."""
        payload = dict(data)
        if not payload.get("memory_id") and fallback_id:
            payload["memory_id"] = fallback_id
        return cls.model_validate(payload)


class MemoryWriteResult(BaseModel):
    """Outcome of a `save_memory` operation including deduplication status."""

    action: Literal["created", "updated", "skipped_duplicate", "rejected_noise"]
    record: MemoryRecord | None = None
    reason: str = ""


class MemorySearchHit(BaseModel):
    """Single ranked memory returned by `recall_memory`."""

    record: MemoryRecord
    score: float = 0.0


class ConsolidationReport(BaseModel):
    """Summary of a memory consolidation pass for a single scope."""

    scope: MemoryScope
    agent_name: str | None = None
    before_count: int
    after_count: int
    merged_count: int
    pruned_count: int
    summary: str
