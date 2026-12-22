"""Production Redis Pub/Sub broker with short-TTL resumable SSE event replay buffer."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import redis.asyncio as aioredis

from harness.agent_server.pubsub.base import (
    MCP_SYNC_CHANNEL,
    SUBTASK_COMPLETED_CHANNEL,
    WAKE_CHANNEL,
    StreamEvent,
    parse_event_seq,
    run_buffer_key,
    run_control_channel,
    run_events_channel,
    run_seq_key,
    subtask_control_channel,
    to_json_safe,
)


class RedisPubSubBroker:
    """Redis-backed `PubSubBroker` supporting wake signals, SSE streaming, replay, and cancel control."""

    def __init__(
        self,
        redis_url: str,
        *,
        resumable_ttl_s: int = 120,
        max_buffer_events: int = 2000,
    ) -> None:
        self._redis_url = redis_url
        self._resumable_ttl_s = max(5, int(resumable_ttl_s))
        self._max_buffer_events = max(50, int(max_buffer_events))
        self._client: aioredis.Redis = aioredis.from_url(
            redis_url,
            decode_responses=True,
        )

    @property
    def client(self) -> aioredis.Redis:
        return self._client

    async def publish_wake(self, run_id: str = "") -> None:
        await self._client.publish(WAKE_CHANNEL, run_id or "wake")

    async def subscribe_wake(self) -> AsyncIterator[str]:
        pubsub = self._client.pubsub()
        await pubsub.subscribe(WAKE_CHANNEL)
        try:
            async for message in pubsub.listen():
                if message.get("type") == "message":
                    yield str(message.get("data") or "")
        finally:
            try:
                await pubsub.unsubscribe(WAKE_CHANNEL)
            finally:
                await pubsub.aclose()

    async def publish_event(
        self,
        run_id: str,
        event: str,
        data: Any,
    ) -> StreamEvent:
        seq_key = run_seq_key(run_id)
        buf_key = run_buffer_key(run_id)
        chan = run_events_channel(run_id)

        seq = int(await self._client.incr(seq_key))
        envelope = StreamEvent(
            id=str(seq),
            event=event,
            data=to_json_safe(data),
            ts=datetime.now(UTC).isoformat(),
        )
        serialized = envelope.to_json()

        seq_ttl = self._resumable_ttl_s if event == "end" else max(self._resumable_ttl_s * 10, 86400)
        pipe = self._client.pipeline(transaction=False)
        pipe.rpush(buf_key, serialized)
        # Bound replay buffer so high-volume long-running runs never OOM Redis
        pipe.ltrim(buf_key, -self._max_buffer_events, -1)
        pipe.expire(buf_key, self._resumable_ttl_s)
        pipe.expire(seq_key, seq_ttl)
        pipe.publish(chan, serialized)
        await pipe.execute()
        return envelope

    async def get_buffered_events(
        self,
        run_id: str,
        *,
        after_event_id: str | None = None,
    ) -> list[StreamEvent]:
        raw_items = await self._client.lrange(run_buffer_key(run_id), 0, -1)
        min_seq = parse_event_seq(after_event_id)
        events: list[StreamEvent] = []
        for raw in raw_items:
            ev = StreamEvent.from_json(raw)
            if parse_event_seq(ev.id) > min_seq:
                events.append(ev)
        return events

    async def subscribe_run_events(
        self,
        run_id: str,
        *,
        last_event_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        chan = run_events_channel(run_id)
        last_sent_seq = parse_event_seq(last_event_id)

        while True:
            pubsub = self._client.pubsub()
            try:
                # Subscribe FIRST before reading replay buffer so zero events are dropped in transit
                await pubsub.subscribe(chan)
                cursor = str(last_sent_seq) if last_sent_seq > 0 else last_event_id
                buffered = await self.get_buffered_events(run_id, after_event_id=cursor)
                for ev in buffered:
                    seq = parse_event_seq(ev.id)
                    if seq > last_sent_seq:
                        last_sent_seq = seq
                        yield ev
                        if ev.event == "end":
                            return

                async for message in pubsub.listen():
                    if message.get("type") != "message":
                        continue
                    ev = StreamEvent.from_json(message["data"])
                    seq = parse_event_seq(ev.id)
                    if seq <= last_sent_seq:
                        continue
                    last_sent_seq = seq
                    yield ev
                    if ev.event == "end":
                        return
                return
            except asyncio.CancelledError:
                raise
            except Exception:
                # Reconnect loop on transient Redis drop while preserving last_sent_seq cursor
                await asyncio.sleep(0.5)
            finally:
                try:
                    await pubsub.unsubscribe(chan)
                except Exception:
                    pass
                try:
                    await pubsub.aclose()
                except Exception:
                    pass

    async def publish_control(
        self,
        run_id: str,
        action: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        msg = json.dumps({"action": action, "payload": to_json_safe(payload or {})})
        await self._client.publish(run_control_channel(run_id), msg)

    async def subscribe_control(self, run_id: str) -> AsyncIterator[dict[str, Any]]:
        chan = run_control_channel(run_id)
        pubsub = self._client.pubsub()
        await pubsub.subscribe(chan)
        try:
            async for message in pubsub.listen():
                if message.get("type") != "message":
                    continue
                raw = message["data"]
                parsed = json.loads(raw) if isinstance(raw, (str, bytes)) else {}
                if isinstance(parsed, dict):
                    yield parsed
        finally:
            try:
                await pubsub.unsubscribe(chan)
            finally:
                await pubsub.aclose()

    async def publish_subtask_event(self, payload: dict[str, Any]) -> None:
        await self._client.publish(
            SUBTASK_COMPLETED_CHANNEL,
            json.dumps(to_json_safe(payload), separators=(",", ":")),
        )

    async def subscribe_subtask_events(self) -> AsyncIterator[dict[str, Any]]:
        pubsub = self._client.pubsub()
        await pubsub.subscribe(SUBTASK_COMPLETED_CHANNEL)
        try:
            async for message in pubsub.listen():
                if message.get("type") != "message":
                    continue
                raw = message["data"]
                parsed = json.loads(raw) if isinstance(raw, (str, bytes)) else {}
                if isinstance(parsed, dict):
                    yield parsed
        finally:
            try:
                await pubsub.unsubscribe(SUBTASK_COMPLETED_CHANNEL)
            finally:
                await pubsub.aclose()

    async def publish_subtask_control(
        self,
        task_id: str,
        action: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        msg = json.dumps({"action": action, "payload": to_json_safe(payload or {})})
        await self._client.publish(subtask_control_channel(task_id), msg)

    async def subscribe_subtask_control(self, task_id: str) -> AsyncIterator[dict[str, Any]]:
        chan = subtask_control_channel(task_id)
        pubsub = self._client.pubsub()
        await pubsub.subscribe(chan)
        try:
            async for message in pubsub.listen():
                if message.get("type") != "message":
                    continue
                raw = message["data"]
                parsed = json.loads(raw) if isinstance(raw, (str, bytes)) else {}
                if isinstance(parsed, dict):
                    yield parsed
        finally:
            try:
                await pubsub.unsubscribe(chan)
            finally:
                await pubsub.aclose()

    async def publish_mcp_sync(self, payload: dict[str, Any]) -> None:
        await self._client.publish(
            MCP_SYNC_CHANNEL,
            json.dumps(to_json_safe(payload), separators=(",", ":")),
        )

    async def subscribe_mcp_sync(self) -> AsyncIterator[dict[str, Any]]:
        pubsub = self._client.pubsub()
        await pubsub.subscribe(MCP_SYNC_CHANNEL)
        try:
            async for message in pubsub.listen():
                if message.get("type") != "message":
                    continue
                raw = message["data"]
                parsed = json.loads(raw) if isinstance(raw, (str, bytes)) else {}
                if isinstance(parsed, dict):
                    yield parsed
        finally:
            try:
                await pubsub.unsubscribe(MCP_SYNC_CHANNEL)
            finally:
                await pubsub.aclose()

    async def ping(self) -> bool:
        try:
            return bool(await self._client.ping())
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.aclose()
