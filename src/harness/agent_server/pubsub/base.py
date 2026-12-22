"""Pub/Sub broker protocol, SSE `StreamEvent` envelope, and JSON-safe LangGraph serializer."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

WAKE_CHANNEL = "harness:queue:wake"
SUBTASK_COMPLETED_CHANNEL = "harness:subtask:completed"
MCP_SYNC_CHANNEL = "harness:mcp:sync"


def run_events_channel(run_id: str) -> str:
    return f"harness:run:{run_id}:events"


def run_buffer_key(run_id: str) -> str:
    return f"harness:run:{run_id}:buffer"


def run_seq_key(run_id: str) -> str:
    return f"harness:run:{run_id}:seq"


def run_control_channel(run_id: str) -> str:
    return f"harness:run:{run_id}:control"


def subtask_control_channel(task_id: str) -> str:
    return f"harness:subtask:{task_id}:control"


def to_json_safe(obj: Any) -> Any:
    """Recursively convert LangChain messages, Pydantic models, interrupts, and datetimes to JSON."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, BaseMessage):
        payload: dict[str, Any] = {
            "type": obj.type,
            "id": getattr(obj, "id", None),
            "content": to_json_safe(obj.content),
        }
        name = getattr(obj, "name", None)
        if name:
            payload["name"] = name
        tool_calls = getattr(obj, "tool_calls", None)
        if tool_calls:
            payload["tool_calls"] = to_json_safe(tool_calls)
        tool_call_id = getattr(obj, "tool_call_id", None)
        if tool_call_id:
            payload["tool_call_id"] = tool_call_id
        status = getattr(obj, "status", None)
        if status:
            payload["status"] = status
        artifact = getattr(obj, "artifact", None)
        if artifact is not None:
            payload["artifact"] = to_json_safe(artifact)
        return payload
    if isinstance(obj, BaseModel):
        return to_json_safe(obj.model_dump())
    if hasattr(obj, "value") and hasattr(obj, "id") and not isinstance(obj, type):
        # LangGraph Interrupt object
        return {
            "id": str(getattr(obj, "id", "")),
            "value": to_json_safe(getattr(obj, "value")),
        }
    if isinstance(obj, datetime):
        return obj.astimezone(UTC).isoformat()
    if isinstance(obj, (UUID, Path)):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_json_safe(item) for item in obj]
    return str(obj)


def parse_event_seq(event_id: str | int | None) -> int:
    if event_id is None:
        return 0
    try:
        return int(str(event_id).strip())
    except (ValueError, TypeError):
        return 0


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """Ordered SSE event envelope broadcast from Queue Workers to API Servers."""

    id: str
    event: str
    data: Any
    ts: str

    def to_json(self) -> str:
        return json.dumps(
            {
                "id": self.id,
                "event": self.event,
                "data": to_json_safe(self.data),
                "ts": self.ts,
            },
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, raw: str | bytes) -> StreamEvent:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        parsed = json.loads(text)
        return cls(
            id=str(parsed["id"]),
            event=str(parsed["event"]),
            data=parsed.get("data"),
            ts=str(parsed.get("ts") or datetime.now(UTC).isoformat()),
        )

    def to_sse_dict(self) -> dict[str, str]:
        """Return dict compatible with `sse_starlette.EventSourceResponse`."""
        return {
            "id": self.id,
            "event": self.event,
            "data": json.dumps(to_json_safe(self.data), separators=(",", ":")),
        }


class PubSubBroker(Protocol):
    """Pub/Sub and short-TTL replay buffer abstraction for API Server <-> Worker messaging."""

    async def publish_wake(self, run_id: str = "") -> None:
        ...

    def subscribe_wake(self) -> AsyncIterator[str]:
        ...

    async def publish_event(
        self,
        run_id: str,
        event: str,
        data: Any,
    ) -> StreamEvent:
        ...

    async def get_buffered_events(
        self,
        run_id: str,
        *,
        after_event_id: str | None = None,
    ) -> list[StreamEvent]:
        ...

    def subscribe_run_events(
        self,
        run_id: str,
        *,
        last_event_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        ...

    async def publish_control(
        self,
        run_id: str,
        action: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        ...

    def subscribe_control(self, run_id: str) -> AsyncIterator[dict[str, Any]]:
        ...

    async def publish_subtask_event(self, payload: dict[str, Any]) -> None:
        ...

    def subscribe_subtask_events(self) -> AsyncIterator[dict[str, Any]]:
        ...

    async def publish_subtask_control(
        self,
        task_id: str,
        action: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        ...

    def subscribe_subtask_control(self, task_id: str) -> AsyncIterator[dict[str, Any]]:
        ...

    async def publish_mcp_sync(self, payload: dict[str, Any]) -> None:
        ...

    def subscribe_mcp_sync(self) -> AsyncIterator[dict[str, Any]]:
        ...

    async def ping(self) -> bool:
        ...

    async def close(self) -> None:
        ...
