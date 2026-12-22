"""MCP server health monitoring, latency tracking, and circuit breaker."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from harness.core.events import emit_custom_event

logger = logging.getLogger(__name__)

HealthState = Literal["healthy", "degraded", "unhealthy", "disabled", "unknown"]
CircuitState = Literal["closed", "open", "half_open"]


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class CircuitBreaker:
    """Three-state circuit breaker (`closed` / `open` / `half_open`) per MCP server."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
    ) -> None:
        self._failure_threshold = max(1, failure_threshold)
        self._recovery_timeout_s = max(0.1, recovery_timeout_s)
        self._state: CircuitState = "closed"
        self._consecutive_failures: int = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        if self._state == "open" and self._opened_at is not None:
            if (time.monotonic() - self._opened_at) >= self._recovery_timeout_s:
                self._state = "half_open"
        return self._state

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    def allow_request(self) -> bool:
        """Return True if a request or health probe may proceed."""
        return self.state in ("closed", "half_open")

    def record_success(self) -> None:
        """Close the circuit and reset failure counters after a successful call/probe."""
        self._consecutive_failures = 0
        self._opened_at = None
        self._state = "closed"

    def record_failure(self) -> CircuitState:
        """Increment failure counter and open the circuit once threshold is reached."""
        self._consecutive_failures += 1
        if self._state == "half_open" or self._consecutive_failures >= self._failure_threshold:
            self._state = "open"
            self._opened_at = time.monotonic()
        return self._state

    def reset(self) -> None:
        """Manually reset the circuit breaker to `closed`."""
        self.record_success()


@dataclass(slots=True)
class ServerHealthSnapshot:
    """Point-in-time health and telemetry summary for a single MCP server."""

    server_name: str
    status: HealthState = "unknown"
    connection_state: str = "disconnected"
    circuit_state: CircuitState = "closed"
    protocol_era: str = "unknown"
    tool_count: int = 0
    consecutive_failures: int = 0
    last_latency_ms: float | None = None
    avg_latency_ms: float | None = None
    last_error: str | None = None
    last_checked_at: str | None = None
    total_calls: int = 0
    failed_calls: int = 0
    _latency_samples: list[float] = field(default_factory=list, repr=False)

    def record_latency(self, latency_ms: float) -> None:
        self.last_latency_ms = round(latency_ms, 2)
        self._latency_samples.append(latency_ms)
        if len(self._latency_samples) > 50:
            self._latency_samples.pop(0)
        self.avg_latency_ms = round(
            sum(self._latency_samples) / len(self._latency_samples),
            2,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "server_name": self.server_name,
            "status": self.status,
            "connection_state": self.connection_state,
            "circuit_state": self.circuit_state,
            "protocol_era": self.protocol_era,
            "tool_count": self.tool_count,
            "consecutive_failures": self.consecutive_failures,
            "last_latency_ms": self.last_latency_ms,
            "avg_latency_ms": self.avg_latency_ms,
            "last_error": self.last_error,
            "last_checked_at": self.last_checked_at,
            "total_calls": self.total_calls,
            "failed_calls": self.failed_calls,
        }


HealthCheckCallback = Callable[[], Awaitable[dict[str, ServerHealthSnapshot]]]


class HealthMonitor:
    """Periodic background health monitor sweeping registered MCP servers."""

    def __init__(
        self,
        check_all: HealthCheckCallback,
        *,
        interval_s: float = 60.0,
    ) -> None:
        self._check_all = check_all
        self._interval_s = max(0.0, float(interval_s))
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._last_statuses: dict[str, HealthState] = {}

    @property
    def is_running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    def start(self) -> None:
        """Start the background periodic health check task if `interval_s > 0`."""
        if self._interval_s <= 0.0 or self.is_running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="harness-mcp-health-monitor")

    async def stop(self) -> None:
        """Stop the background periodic health check task cleanly."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def run_once(self) -> dict[str, ServerHealthSnapshot]:
        """Run one immediate health sweep across all servers and emit change events."""
        snapshots = await self._check_all()
        for name, snap in snapshots.items():
            prev = self._last_statuses.get(name)
            if prev is not None and prev != snap.status:
                emit_custom_event(
                    "mcp_server_health_changed",
                    {
                        "server": name,
                        "previous_status": prev,
                        "status": snap.status,
                        "circuit_state": snap.circuit_state,
                        "last_error": snap.last_error,
                    },
                )
            self._last_statuses[name] = snap.status
        return snapshots

    async def _loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(self._interval_s)
                if not self._running:
                    break
                await self.run_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("MCP health monitor sweep error: %s", exc)
