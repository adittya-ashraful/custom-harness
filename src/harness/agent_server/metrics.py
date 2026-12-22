"""Observability: Prometheus text exposition metrics, structured JSON logging, and traceparent context."""

from __future__ import annotations

import json
import logging
import threading
import time
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

_log_run_id: ContextVar[str | None] = ContextVar("harness_log_run_id", default=None)
_log_thread_id: ContextVar[str | None] = ContextVar("harness_log_thread_id", default=None)
_log_task_id: ContextVar[str | None] = ContextVar("harness_log_task_id", default=None)
_log_traceparent: ContextVar[str | None] = ContextVar("harness_log_traceparent", default=None)


def bind_log_context(
    *,
    run_id: str | None = None,
    thread_id: str | None = None,
    task_id: str | None = None,
    traceparent: str | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Bind run/thread/task/traceparent metadata to structured log contextvars."""
    return (
        _log_run_id.set(run_id),
        _log_thread_id.set(thread_id),
        _log_task_id.set(task_id),
        _log_traceparent.set(traceparent),
    )


def reset_log_context(tokens: tuple[Any, Any, Any, Any]) -> None:
    t1, t2, t3, t4 = tokens
    _log_run_id.reset(t1)
    _log_thread_id.reset(t2)
    _log_task_id.reset(t3)
    _log_traceparent.reset(t4)


class StructuredJSONFormatter(logging.Formatter):
    """Formats log records as single-line JSON including run_id, thread_id, task_id, and traceparent."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        run_id = _log_run_id.get()
        thread_id = _log_thread_id.get()
        task_id = _log_task_id.get()
        traceparent = _log_traceparent.get()
        if run_id:
            payload["run_id"] = run_id
        if thread_id:
            payload["thread_id"] = thread_id
        if task_id:
            payload["task_id"] = task_id
        if traceparent:
            payload["traceparent"] = traceparent
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_json_logging(level: int = logging.INFO) -> None:
    """Configure root logger with structured JSON formatting."""
    root = logging.getLogger()
    root.setLevel(level)
    handler = logging.StreamHandler()
    handler.setFormatter(StructuredJSONFormatter())
    root.handlers = [handler]


def _escape_label_val(val: str) -> str:
    return val.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{_escape_label_val(v)}"' for k, v in labels)
    return f"{{{inner}}}"


class MetricsRegistry:
    """Thread-safe zero-dependency Prometheus text-format metrics registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._help: dict[str, tuple[str, str]] = {
            "harness_runs_created_total": ("counter", "Total durable runs enqueued."),
            "harness_runs_completed_total": ("counter", "Total durable runs completed by terminal status."),
            "harness_runs_retried_total": ("counter", "Total parent runs scheduled for transient retry."),
            "harness_subtasks_completed_total": ("counter", "Total subtasks reaching terminal status."),
            "harness_subtask_retries_total": ("counter", "Total subtask retry attempts."),
            "harness_webhooks_delivered_total": ("counter", "Total run completion webhook deliveries."),
            "harness_http_requests_total": ("counter", "Total HTTP API requests handled."),
            "harness_active_workers": ("gauge", "Current active queue workers observed."),
            "harness_active_jobs": ("gauge", "Current in-flight jobs across workers."),
            "harness_uptime_seconds": ("gauge", "Process uptime in seconds."),
        }
        self._started_at = time.monotonic()

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + value

    def set_gauge(self, name: str, value: float, **labels: str) -> None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            self._gauges[key] = float(value)

    def render_prometheus(self) -> str:
        """Render all registered counters and gauges in Prometheus exposition format 0.0.4."""
        self.set_gauge("harness_uptime_seconds", round(time.monotonic() - self._started_at, 3))
        lines: list[str] = []
        emitted_headers: set[str] = set()

        with self._lock:
            counters_copy = list(self._counters.items())
            gauges_copy = list(self._gauges.items())

        def _emit_header(metric_name: str, default_type: str) -> None:
            if metric_name in emitted_headers:
                return
            emitted_headers.add(metric_name)
            mtype, help_text = self._help.get(metric_name, (default_type, metric_name))
            lines.append(f"# HELP {metric_name} {help_text}")
            lines.append(f"# TYPE {metric_name} {mtype}")

        for (name, labels), val in sorted(counters_copy):
            _emit_header(name, "counter")
            lines.append(f"{name}{_format_labels(labels)} {val}")

        for (name, labels), val in sorted(gauges_copy):
            _emit_header(name, "gauge")
            lines.append(f"{name}{_format_labels(labels)} {val}")

        return "\n".join(lines) + "\n"


_GLOBAL_METRICS = MetricsRegistry()


def get_metrics_registry() -> MetricsRegistry:
    """Return the process-wide Prometheus `MetricsRegistry`."""
    return _GLOBAL_METRICS
