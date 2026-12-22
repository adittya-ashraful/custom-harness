"""In-memory `PubSubBroker` with TTL replay buffer for offline development and unit tests."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from harness.agent_server.pubsub.base import StreamEvent, parse_event_seq, to_json_safe


class InMemoryPubSubBroker:
    """Asyncio in-memory Pub/Sub broker implementing subscribe-first + replay deduplication."""

    def __init__(self, *, resumable_ttl_s: int = 120) -> None:
        self._resumable_ttl_s = max(1, int(resumable_ttl_s))
        self._wake_subscribers: set[asyncio.Queue[str]] = set()
        self._event_subscribers: dict[str, set[asyncio.Queue[StreamEvent]]] = {}
        self._control_subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}
        self._subtask_event_subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._subtask_control_subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}
        self._mcp_sync_subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._subtask_event_history: list[dict[str, Any]] = []
        self._buffers: dict[str, tuple[float, list[StreamEvent]]] = {}
        self._seqs: dict[str, int] = {}
        self._closed = False

    def _prune_expired_buffers(self) -> None:
        now = time.monotonic()
        expired = [rid for rid, (exp, _) in self._buffers.items() if exp <= now]
        for rid in expired:
            self._buffers.pop(rid, None)

    async def publish_wake(self, run_id: str = "") -> None:
        for q in list(self._wake_subscribers):
            try:
                q.put_nowait(run_id)
            except asyncio.QueueFull:
                pass

    async def subscribe_wake(self) -> AsyncIterator[str]:
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=256)
        self._wake_subscribers.add(q)
        try:
            while not self._closed:
                item = await q.get()
                yield item
        finally:
            self._wake_subscribers.discard(q)

    async def publish_event(
        self,
        run_id: str,
        event: str,
        data: Any,
    ) -> StreamEvent:
        self._prune_expired_buffers()
        seq = self._seqs.get(run_id, 0) + 1
        self._seqs[run_id] = seq
        envelope = StreamEvent(
            id=str(seq),
            event=event,
            data=to_json_safe(data),
            ts=datetime.now(UTC).isoformat(),
        )
        exp = time.monotonic() + self._resumable_ttl_s
        existing = self._buffers.get(run_id)
        if existing is None:
            self._buffers[run_id] = (exp, [envelope])
        else:
            existing[1].append(envelope)
            self._buffers[run_id] = (exp, existing[1])

        for q in list(self._event_subscribers.get(run_id, ())):
            await q.put(envelope)
        return envelope

    async def get_buffered_events(
        self,
        run_id: str,
        *,
        after_event_id: str | None = None,
    ) -> list[StreamEvent]:
        self._prune_expired_buffers()
        entry = self._buffers.get(run_id)
        if entry is None:
            return []
        min_seq = parse_event_seq(after_event_id)
        return [ev for ev in entry[1] if parse_event_seq(ev.id) > min_seq]

    async def subscribe_run_events(
        self,
        run_id: str,
        *,
        last_event_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        # Subscribe FIRST before reading replay buffer so zero events can slip between replay and live
        q: asyncio.Queue[StreamEvent] = asyncio.Queue()
        subs = self._event_subscribers.setdefault(run_id, set())
        subs.add(q)
        last_sent_seq = parse_event_seq(last_event_id)

        try:
            buffered = await self.get_buffered_events(run_id, after_event_id=last_event_id)
            for ev in buffered:
                seq = parse_event_seq(ev.id)
                if seq > last_sent_seq:
                    last_sent_seq = seq
                    yield ev
                    if ev.event == "end":
                        return

            while not self._closed:
                ev = await q.get()
                seq = parse_event_seq(ev.id)
                if seq <= last_sent_seq:
                    continue
                last_sent_seq = seq
                yield ev
                if ev.event == "end":
                    return
        finally:
            subs.discard(q)
            if not subs:
                self._event_subscribers.pop(run_id, None)

    async def publish_control(
        self,
        run_id: str,
        action: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        msg = {"action": action, "payload": dict(payload or {})}
        for q in list(self._control_subscribers.get(run_id, ())):
            await q.put(msg)

    async def subscribe_control(self, run_id: str) -> AsyncIterator[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        subs = self._control_subscribers.setdefault(run_id, set())
        subs.add(q)
        try:
            while not self._closed:
                yield await q.get()
        finally:
            subs.discard(q)
            if not subs:
                self._control_subscribers.pop(run_id, None)

    async def publish_subtask_event(self, payload: dict[str, Any]) -> None:
        safe = to_json_safe(payload)
        self._subtask_event_history.append(safe)
        for q in list(self._subtask_event_subscribers):
            await q.put(safe)

    async def subscribe_subtask_events(self) -> AsyncIterator[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subtask_event_subscribers.add(q)
        try:
            while not self._closed:
                yield await q.get()
        finally:
            self._subtask_event_subscribers.discard(q)

    async def publish_subtask_control(
        self,
        task_id: str,
        action: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        msg = {"action": action, "payload": to_json_safe(payload or {})}
        for q in list(self._subtask_control_subscribers.get(task_id, ())):
            await q.put(msg)

    async def subscribe_subtask_control(self, task_id: str) -> AsyncIterator[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        subs = self._subtask_control_subscribers.setdefault(task_id, set())
        subs.add(q)
        try:
            while not self._closed:
                yield await q.get()
        finally:
            subs.discard(q)
            if not subs:
                self._subtask_control_subscribers.pop(task_id, None)

    async def publish_mcp_sync(self, payload: dict[str, Any]) -> None:
        safe = to_json_safe(payload)
        for q in list(self._mcp_sync_subscribers):
            await q.put(safe)

    async def subscribe_mcp_sync(self) -> AsyncIterator[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._mcp_sync_subscribers.add(q)
        try:
            while not self._closed:
                yield await q.get()
        finally:
            self._mcp_sync_subscribers.discard(q)

    async def ping(self) -> bool:
        return not self._closed

    async def close(self) -> None:
        self._closed = True
        self._wake_subscribers.clear()
        self._event_subscribers.clear()
        self._control_subscribers.clear()
        self._subtask_event_subscribers.clear()
        self._subtask_control_subscribers.clear()
        self._mcp_sync_subscribers.clear()
