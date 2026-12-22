"""Horizontally scalable Queue Worker execution engine for the Distributed Agent Server.

Workers consume durable `pending` runs from PostgreSQL (or InMemoryQueueStore), enforce
per-thread mutual exclusion via monotonic fencing-token leases, execute the compiled
LangGraph orchestrator graph with configurable durability, and stream real-time events
over Redis Pub/Sub.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import socket
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from harness.agent_server.metrics import (
    bind_log_context,
    configure_json_logging,
    get_metrics_registry,
    reset_log_context,
)
from harness.agent_server.orchestration.manager import SubtaskOrchestrationManager
from harness.agent_server.orchestration.scheduler import DualConcurrencyScheduler
from harness.agent_server.pubsub.base import PubSubBroker, to_json_safe
from harness.agent_server.pubsub.memory import InMemoryPubSubBroker
from harness.agent_server.pubsub.redis import RedisPubSubBroker
from harness.agent_server.queue.base import QueueStore
from harness.agent_server.queue.memory import InMemoryQueueStore
from harness.agent_server.queue.models import LeaseLostError, RunRecord
from harness.agent_server.queue.postgres import PostgresQueueStore
from harness.agent_server.routers.crons import compute_next_cron_run
from harness.agent_server.runtime import _should_use_postgres_redis
from harness.agent_server.subtasks.dispatcher import (
    WAITING_FOR_SUBTASKS_INTERRUPT_TYPE,
    SubtaskDispatcher,
)
from harness.agent_server.subtasks.models import (
    SubtaskLeaseLostError,
    SubtaskRecord,
    SubtaskRetryPolicy,
    utc_now,
)
from harness.agent_server.subtasks.recovery import SubtaskRecoverySweeper
from harness.agent_server.subtasks.store import (
    InMemorySubtaskStore,
    PostgresSubtaskStore,
    SubtaskStore,
)
from harness.core.events import bind_event_context, parse_todo_counts, reset_event_context
from harness.core.paths import assert_no_path_collision, normalize_vfs_path
from harness.core.settings import ConfigurationError, Settings
from harness.core.spawner import AsyncTaskManager
from harness.graph import SYSTEM_PROMPT_PATH, build_harness_graph
from harness.mcp.auth import validate_mcp_url_ssrf
from harness.mcp.config import MCPServerConfig
from harness.mcp.manager import MCPManager
from harness.mcp.store import (
    InMemoryMCPConfigStore,
    MCPConfigStore,
    PostgresMCPConfigStore,
)
from harness.memory.manager import MemoryManager
from harness.memory.store import MemoryPersistenceManager
from harness.state import SubTask, is_live_file, make_file_entry, merge_files
from harness.subagents.registry import CompiledSubAgentSpec, SubAgentRegistry
from harness.subagents.worker import (
    ModelResolver,
    _run_sync_runnable_with_timeout,
    build_compiled_subagent_input,
    build_worker_graph,
    build_worker_initial_input,
    extract_compiled_subagent_output,
    patch_dangling_tool_calls,
)
from harness.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def _extract_final_ai_text(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            content = getattr(msg, "content", "")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                parts = [
                    str(b.get("text") or "")
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                return "\n".join(p for p in parts if p).strip()
            return str(content).strip()
    return ""


def _extract_snapshot_interrupts(snapshot: Any) -> list[dict[str, Any]]:
    """Extract normalized `{id, value}` interrupt records from a LangGraph `StateSnapshot`."""
    interrupts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    raw_top = getattr(snapshot, "interrupts", None) or ()
    for item in raw_top:
        iid = str(getattr(item, "id", "") or "")
        val = to_json_safe(getattr(item, "value", item))
        if iid and iid in seen_ids:
            continue
        if iid:
            seen_ids.add(iid)
        interrupts.append({"id": iid, "value": val})

    if not interrupts:
        for task in getattr(snapshot, "tasks", None) or ():
            for item in getattr(task, "interrupts", None) or ():
                iid = str(getattr(item, "id", "") or "")
                val = to_json_safe(getattr(item, "value", item))
                if iid and iid in seen_ids:
                    continue
                if iid:
                    seen_ids.add(iid)
                interrupts.append({"id": iid, "value": val})

    return interrupts


def _is_waiting_for_subtasks_interrupt(interrupts: list[dict[str, Any]]) -> bool:
    """Return True when the graph paused specifically to wait for durable subtasks."""
    for item in interrupts:
        val = item.get("value") if isinstance(item, dict) else None
        if isinstance(val, dict) and val.get("type") == WAITING_FOR_SUBTASKS_INTERRUPT_TYPE:
            return True
    return False


def _build_graph_input(run: RunRecord) -> Any:
    """Convert a queued `RunRecord` into a LangGraph input dict or `Command(resume=...)`."""
    if isinstance(run.command, dict) and (
        "resume" in run.command or "update" in run.command or "goto" in run.command
    ):
        cmd_kwargs: dict[str, Any] = {}
        if "resume" in run.command:
            cmd_kwargs["resume"] = run.command["resume"]
        if run.command.get("update") is not None:
            cmd_kwargs["update"] = run.command["update"]
        if run.command.get("goto") is not None:
            cmd_kwargs["goto"] = run.command["goto"]
        return Command(**cmd_kwargs)

    raw_input = run.input if isinstance(run.input, dict) else {}
    payload: dict[str, Any] = {}

    if "messages" in raw_input and isinstance(raw_input["messages"], list):
        msgs: list[Any] = []
        for item in raw_input["messages"]:
            if isinstance(item, dict) and "content" in item:
                role = str(item.get("role") or item.get("type") or "user").lower()
                if role in ("user", "human"):
                    msgs.append(HumanMessage(content=item["content"]))
                else:
                    msgs.append(item)
            elif isinstance(item, str):
                msgs.append(HumanMessage(content=item))
            else:
                msgs.append(item)
        payload["messages"] = msgs
    elif "message" in raw_input and raw_input["message"] is not None:
        payload["messages"] = [HumanMessage(content=str(raw_input["message"]))]
    else:
        payload["messages"] = []

    initial_files = raw_input.get("initial_files")
    if isinstance(initial_files, dict) and initial_files:
        norm_files: dict[str, Any] = {}
        for path, content in initial_files.items():
            norm_path = normalize_vfs_path(str(path), default_dir="/")
            assert_no_path_collision(norm_path, norm_files.keys())
            norm_files[norm_path] = make_file_entry(str(content), writer="user")
        payload["files"] = norm_files
    elif isinstance(raw_input.get("files"), dict) and raw_input["files"]:
        norm_raw: dict[str, Any] = {}
        for path, rec in raw_input["files"].items():
            norm_path = normalize_vfs_path(str(path), default_dir="/")
            norm_raw[norm_path] = rec
        payload["files"] = norm_raw

    return payload


def _resolve_stream_modes(run: RunRecord) -> list[str]:
    raw = (run.config or {}).get("stream_mode")
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    if isinstance(raw, list) and raw:
        return [str(m).strip() for m in raw if str(m).strip()]
    return ["updates", "custom"]


def _is_transient_run_error(exc: BaseException) -> bool:
    """Return True when a parent run failure is transient and eligible for exponential backoff retry."""
    if isinstance(exc, (ConnectionError, TimeoutError, asyncio.TimeoutError, httpx.TransportError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in (408, 429, 500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    transient_markers = (
        "rate limit",
        "too many requests",
        "429",
        "502 bad gateway",
        "503 service unavailable",
        "504 gateway timeout",
        "temporarily unavailable",
        "connection reset",
        "broken pipe",
    )
    return any(marker in msg for marker in transient_markers)


class QueueWorker:
    """Stateless execution worker container claiming durable runs and streaming via Pub/Sub.

    Enforces:
    - Bounded concurrency up to `N_JOBS_PER_WORKER` (default: 10).
    - Exclusive per-thread lease + monotonic `fencing_token` validation on every write.
    - Background lease heartbeat renewal that aborts execution immediately if lease is lost.
    - Real-time event broadcasting + short-TTL replay buffer via `PubSubBroker`.
    - Strict HITL / MCP elicitation interrupt detection and `Command(resume=...)` execution.
    - Graceful shutdown preserving in-flight runs or requeuing safely on force-stop.
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        worker_id: str | None = None,
        n_jobs_per_worker: int | None = None,
        max_subagents_per_run: int | None = None,
        queue_store: QueueStore | None = None,
        subtask_store: SubtaskStore | None = None,
        pubsub_broker: PubSubBroker | None = None,
        persistence: MemoryPersistenceManager | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        store: BaseStore | None = None,
        tool_registry: ToolRegistry | None = None,
        subagent_registry: SubAgentRegistry | None = None,
        mcp_config_store: MCPConfigStore | None = None,
        mcp_manager: MCPManager | None = None,
        initial_mcp_servers: Iterable[MCPServerConfig] | None = None,
        model_resolver: ModelResolver | BaseChatModel | None = None,
        summary_model: BaseChatModel | None = None,
        graph: CompiledStateGraph | None = None,
        enable_mcp: bool = True,
        enable_subtask_orchestration: bool = True,
        subtask_retry_policy: SubtaskRetryPolicy | None = None,
        enable_vector_index: bool = True,
        system_prompt: str | None = None,
        prompt_path: Path | str = SYSTEM_PROMPT_PATH,
        webhook_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings or Settings()
        self._hostname = socket.gethostname()
        self._worker_id = worker_id or f"worker_{self._hostname}_{uuid.uuid4().hex[:8]}"
        self._n_jobs = (
            n_jobs_per_worker
            if n_jobs_per_worker is not None
            else self._settings.n_jobs_per_worker
        )
        self._max_subagents_per_run = (
            max_subagents_per_run
            if max_subagents_per_run is not None
            else self._settings.max_subagents_per_run
        )
        self._lease_ttl_s = self._settings.queue_lease_ttl_s
        self._poll_interval_s = self._settings.queue_poll_interval_s
        self._subtask_lease_ttl_s = self._settings.subtask_lease_ttl_s
        self._subtask_heartbeat_interval_s = self._settings.subtask_heartbeat_interval_s
        self._subtask_retry_policy = subtask_retry_policy or SubtaskRetryPolicy(
            max_attempts=self._settings.subtask_max_attempts,
            base_delay_s=self._settings.subtask_retry_base_delay_s,
            max_delay_s=self._settings.subtask_retry_max_delay_s,
        )

        self._queue_store = queue_store
        self._owns_queue_store = queue_store is None
        self._subtask_store = subtask_store
        self._owns_subtask_store = subtask_store is None
        self._enable_subtask_orchestration = enable_subtask_orchestration or (
            subtask_store is not None
        )
        self._broker = pubsub_broker
        self._owns_broker = pubsub_broker is None
        self._persistence = persistence
        self._owns_persistence = persistence is None and checkpointer is None
        self._custom_checkpointer = checkpointer
        self._custom_store = store

        self._tool_registry = tool_registry or ToolRegistry(include_delegation=False)
        self._subagent_registry = subagent_registry or SubAgentRegistry(
            tool_registry=self._tool_registry
        )
        self._tool_registry.register_delegation_tools(self._subagent_registry)
        self._tool_registry.register_mcp_management_tools()

        self._mcp_config_store = mcp_config_store
        self._mcp_manager = mcp_manager
        self._owns_mcp = mcp_manager is None and enable_mcp
        self._enable_mcp = enable_mcp or (mcp_manager is not None)
        self._initial_mcp_servers = list(initial_mcp_servers or [])

        self._model_resolver = model_resolver
        self._summary_model = summary_model
        self._custom_graph = graph
        self._enable_vector_index = enable_vector_index
        self._system_prompt = system_prompt
        self._prompt_path = prompt_path
        self._webhook_transport = webhook_transport

        self._checkpointer: BaseCheckpointSaver | None = None
        self._store: BaseStore | None = None
        self._memory_manager: MemoryManager | None = None
        self._task_manager: AsyncTaskManager | None = None
        self._orchestration_manager: SubtaskOrchestrationManager | None = None
        self._subtask_dispatcher: SubtaskDispatcher | None = None
        self._recovery_sweeper: SubtaskRecoverySweeper | None = None
        self._scheduler = DualConcurrencyScheduler(
            n_jobs_per_worker=self._n_jobs,
            max_subagents_per_run=self._max_subagents_per_run,
        )
        self._worker_graph: CompiledStateGraph | None = None
        self._graph: CompiledStateGraph | None = None

        self._started = False
        self._stopping = False
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._running_tasks: dict[str, asyncio.Task[None]] = {}
        self._running_subtasks: dict[str, asyncio.Task[None]] = {}
        self._max_observed_concurrency = 0

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def n_jobs_per_worker(self) -> int:
        return self._n_jobs

    @property
    def max_subagents_per_run(self) -> int:
        return self._max_subagents_per_run

    @property
    def active_jobs(self) -> int:
        return self._scheduler.total_active

    @property
    def active_subtasks(self) -> int:
        return self._scheduler.active_subtasks

    @property
    def max_observed_concurrency(self) -> int:
        return max(self._max_observed_concurrency, self._scheduler.max_observed_total)

    @property
    def scheduler(self) -> DualConcurrencyScheduler:
        return self._scheduler

    @property
    def queue_store(self) -> QueueStore:
        if self._queue_store is None:
            raise RuntimeError("QueueWorker is not started. Call startup() first.")
        return self._queue_store

    @property
    def subtask_store(self) -> SubtaskStore:
        if self._subtask_store is None:
            raise RuntimeError("SubtaskStore is not initialized. Call startup() first.")
        return self._subtask_store

    @property
    def orchestration_manager(self) -> SubtaskOrchestrationManager | None:
        return self._orchestration_manager

    @property
    def subtask_dispatcher(self) -> SubtaskDispatcher | None:
        return self._subtask_dispatcher

    @property
    def recovery_sweeper(self) -> SubtaskRecoverySweeper | None:
        return self._recovery_sweeper

    @property
    def pubsub_broker(self) -> PubSubBroker:
        if self._broker is None:
            raise RuntimeError("QueueWorker is not started. Call startup() first.")
        return self._broker

    @property
    def graph(self) -> CompiledStateGraph:
        if self._graph is None:
            raise RuntimeError("QueueWorker is not started. Call startup() first.")
        return self._graph

    async def startup(self) -> QueueWorker:
        """Initialize persistence, durable queue, Pub/Sub broker, MCP servers, and graph."""
        if self._started:
            return self

        use_pg_redis = _should_use_postgres_redis(self._settings)

        # 1. Persistence (Postgres Checkpointer + BaseStore or In-Memory fallback)
        if self._custom_checkpointer is not None and self._custom_store is not None:
            self._checkpointer = self._custom_checkpointer
            self._store = self._custom_store
        elif self._persistence is not None:
            if not self._persistence.is_ready:
                await self._persistence.startup()
            self._checkpointer = self._custom_checkpointer or self._persistence.checkpointer
            self._store = self._custom_store or self._persistence.store
        elif use_pg_redis or self._settings.supabase_db_uri is not None:
            self._persistence = MemoryPersistenceManager(
                self._settings,
                enable_vector_index=self._enable_vector_index,
            )
            await self._persistence.startup()
            self._checkpointer = self._custom_checkpointer or self._persistence.checkpointer
            self._store = self._custom_store or self._persistence.store
        else:
            self._checkpointer = self._custom_checkpointer or MemorySaver()
            self._store = self._custom_store or InMemoryStore()

        self._memory_manager = MemoryManager(self._store, settings=self._settings)

        # Inject shared checkpointer into default LazySQLSubAgentRunnable to prevent MemorySaver leaks
        sql_spec = self._subagent_registry.get("sql_agent")
        if sql_spec is not None and hasattr(getattr(sql_spec, "runnable", None), "bind_checkpointer"):
            sql_spec.runnable.bind_checkpointer(self._checkpointer)

        # 2. Durable QueueStore
        if self._queue_store is None:
            if self._persistence is not None and self._persistence.pool is not None:
                self._queue_store = PostgresQueueStore(self._persistence.pool)
            else:
                self._queue_store = InMemoryQueueStore()
        await self._queue_store.setup()

        # 3. Pub/Sub Broker
        if self._broker is None:
            if self._settings.redis_url is not None and self._settings.agent_server_backend != "memory":
                self._broker = RedisPubSubBroker(
                    self._settings.redis_url.get_secret_value(),
                    resumable_ttl_s=self._settings.resumable_stream_ttl_seconds,
                )
            else:
                self._broker = InMemoryPubSubBroker(
                    resumable_ttl_s=self._settings.resumable_stream_ttl_seconds
                )

        # 3b. Durable Async Sub-Agent Orchestration (SubtaskStore + Manager + Dispatcher + Sweeper)
        if self._enable_subtask_orchestration:
            if self._subtask_store is None:
                if self._persistence is not None and self._persistence.pool is not None:
                    self._subtask_store = PostgresSubtaskStore(self._persistence.pool)
                else:
                    self._subtask_store = InMemorySubtaskStore()
            await self._subtask_store.setup()
            self._orchestration_manager = SubtaskOrchestrationManager(
                queue_store=self._queue_store,
                subtask_store=self._subtask_store,
                pubsub_broker=self._broker,
            )
            self._subtask_dispatcher = SubtaskDispatcher(
                subtask_store=self._subtask_store,
                pubsub_broker=self._broker,
                default_max_attempts=self._subtask_retry_policy.max_attempts,
            )
            self._recovery_sweeper = SubtaskRecoverySweeper(
                subtask_store=self._subtask_store,
                orchestration_manager=self._orchestration_manager,
                pubsub_broker=self._broker,
                retry_policy=self._subtask_retry_policy,
                sweep_interval_s=self._settings.subtask_recovery_interval_s,
            )

        # 4. Distributed MCP 2.0 Config Store & Manager (Workers own execution of MCP tools)
        if self._mcp_config_store is None:
            if self._persistence is not None and self._persistence.pool is not None:
                self._mcp_config_store = PostgresMCPConfigStore(self._persistence.pool)
            else:
                self._mcp_config_store = InMemoryMCPConfigStore()
        await self._mcp_config_store.setup()

        if self._enable_mcp:
            if self._mcp_manager is None:
                self._mcp_manager = MCPManager(
                    self._settings,
                    servers=self._initial_mcp_servers,
                    tool_registry=self._tool_registry,
                    token_store=self._store,
                    start_health_monitor=True,
                )
            if not self._mcp_manager.is_started:
                await self._mcp_manager.startup()
            await self.sync_mcp_from_store()

        # 5. Sub-Agent Worker Graph, AsyncTaskManager, and Main LangGraph Orchestrator
        self._worker_graph = build_worker_graph(
            settings=self._settings,
            subagent_registry=self._subagent_registry,
            model_resolver=self._model_resolver,
            checkpointer=self._checkpointer,
            memory_manager=self._memory_manager,
            mcp_manager=self._mcp_manager,
            emit_events=True,
        )
        self._task_manager = AsyncTaskManager(
            settings=self._settings,
            subagent_registry=self._subagent_registry,
            model_resolver=self._model_resolver,
            checkpointer=self._checkpointer,
            langgraph_store=self._store,
            memory_manager=self._memory_manager,
            mcp_manager=self._mcp_manager,
        )
        self._graph = self._custom_graph or build_harness_graph(
            settings=self._settings,
            tool_registry=self._tool_registry,
            subagent_registry=self._subagent_registry,
            model_resolver=self._model_resolver,
            summary_model=self._summary_model,
            checkpointer=self._checkpointer,
            task_manager=self._task_manager,
            memory_manager=self._memory_manager,
            mcp_manager=self._mcp_manager,
            subtask_dispatcher=self._subtask_dispatcher,
            system_prompt=self._system_prompt,
            prompt_path=self._prompt_path,
            emit_events=True,
        )

        self._stopping = False
        self._stop_event.clear()
        self._started = True
        await self._queue_store.heartbeat_worker(
            worker_id=self._worker_id,
            hostname=self._hostname,
            max_jobs=self._n_jobs,
            active_jobs=0,
        )
        return self

    def request_stop(self) -> None:
        """Signal the worker queue loop to stop claiming new runs and drain gracefully."""
        self._stopping = True
        self._stop_event.set()
        self._wake_event.set()

    async def shutdown(self) -> None:
        """Drain or cancel active runs and subtasks, release leases, and close resources."""
        self.request_stop()

        if self._recovery_sweeper is not None:
            await self._recovery_sweeper.stop()

        all_in_flight = list(self._running_tasks.values()) + list(self._running_subtasks.values())
        if all_in_flight:
            _, still_running = await asyncio.wait(
                all_in_flight,
                timeout=self._settings.worker_shutdown_grace_s,
            )
            if still_running:
                for t in still_running:
                    t.cancel()
                await asyncio.gather(*still_running, return_exceptions=True)
            self._running_tasks.clear()
            self._running_subtasks.clear()

        if self._queue_store is not None:
            try:
                await self._queue_store.remove_worker(self._worker_id)
            except Exception:
                pass

        if self._task_manager is not None:
            await self._task_manager.shutdown()
            self._task_manager = None

        if self._owns_mcp and self._mcp_manager is not None:
            await self._mcp_manager.shutdown()
            self._mcp_manager = None

        if self._owns_broker and self._broker is not None:
            await self._broker.close()
            self._broker = None

        if self._owns_persistence and self._persistence is not None and self._persistence.is_ready:
            await self._persistence.shutdown()
            self._persistence = None

        try:
            from harness.subagents.sql_agent.database import dispose_shared_db_engine

            await dispose_shared_db_engine()
        except Exception:
            pass

        self._started = False

    async def __aenter__(self) -> QueueWorker:
        return await self.startup()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        await self.shutdown()

    async def drain_available_once(self) -> int:
        """Claim and dispatch eligible parent runs and durable subtasks up to `n_jobs_per_worker`."""
        if not self._started:
            await self.startup()
        dispatched = 0
        while not self._stopping and self._scheduler.has_free_slot():
            work = await self._scheduler.claim_next_work(
                worker_id=self._worker_id,
                queue_store=self.queue_store,
                subtask_store=(
                    self._subtask_store if self._enable_subtask_orchestration else None
                ),
                run_lease_ttl_s=self._lease_ttl_s,
                subtask_lease_ttl_s=self._subtask_lease_ttl_s,
            )
            if work is None:
                break
            if work.kind == "run" and work.run is not None:
                run = work.run
                self._scheduler.mark_run_active(run.run_id)
                task = asyncio.create_task(
                    self._execute_run_wrapper(run),
                    name=f"agent-run-{run.run_id}",
                )
                self._running_tasks[run.run_id] = task
            elif work.kind == "subtask" and work.subtask is not None:
                subtask = work.subtask
                tid = str(subtask.task_id)
                self._scheduler.mark_subtask_active(tid)
                task = asyncio.create_task(
                    self._execute_subtask_wrapper(subtask),
                    name=f"agent-subtask-{tid}",
                )
                self._running_subtasks[tid] = task
            self._max_observed_concurrency = max(
                self._max_observed_concurrency,
                self._scheduler.max_observed_total,
            )
            dispatched += 1
        return dispatched

    async def run_forever(self) -> None:
        """Run the durable queue listener loop (runs, subtasks, and stale-lease recovery)."""
        if not self._started:
            await self.startup()

        wake_task = asyncio.create_task(self._wake_listener(), name="worker-wake-listener")
        hb_task = asyncio.create_task(self._heartbeat_loop(), name="worker-heartbeat-loop")
        cron_task = asyncio.create_task(self._cron_scheduler_loop(), name="worker-cron-loop")
        mcp_sync_task = (
            asyncio.create_task(self._mcp_sync_listener(), name="worker-mcp-sync-listener")
            if self._enable_mcp and self._mcp_manager is not None
            else None
        )
        if self._recovery_sweeper is not None:
            self._recovery_sweeper.start()

        try:
            while not self._stopping:
                await self.drain_available_once()
                self._wake_event.clear()
                if self._stopping:
                    break
                try:
                    await asyncio.wait_for(
                        self._wake_event.wait(),
                        timeout=self._poll_interval_s,
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    pass
        finally:
            if self._recovery_sweeper is not None:
                await self._recovery_sweeper.stop()
            wake_task.cancel()
            hb_task.cancel()
            cron_task.cancel()
            cancel_tasks = [wake_task, hb_task, cron_task]
            if mcp_sync_task is not None:
                mcp_sync_task.cancel()
                cancel_tasks.append(mcp_sync_task)
            await asyncio.gather(*cancel_tasks, return_exceptions=True)

    async def tick_crons_once(self) -> list[RunRecord]:
        """Claim any due durable crons and enqueue their corresponding runs."""
        if not self._started:
            await self.startup()
        due_crons = await self.queue_store.claim_due_crons(
            next_run_fn=compute_next_cron_run,
            limit=20,
        )
        enqueued: list[RunRecord] = []
        for cron in due_crons:
            try:
                target_thread = cron.thread_id or f"cron_{cron.cron_id}"
                run, _ = await self.queue_store.create_run(
                    thread_id=target_thread,
                    user_id=cron.user_id,
                    graph_id=cron.graph_id,
                    input_data=dict(cron.input),
                    config={**dict(cron.config), "cron_id": cron.cron_id},
                    webhook_url=cron.webhook_url,
                    if_not_exists="create",
                )
                enqueued.append(run)
                await self.pubsub_broker.publish_wake(run.run_id)
            except Exception as exc:
                logger.warning("Failed to enqueue run for cron %s: %s", cron.cron_id, exc)
        return enqueued

    async def _cron_scheduler_loop(self) -> None:
        while not self._stopping:
            try:
                await self.tick_crons_once()
                await asyncio.sleep(self._settings.cron_poll_interval_s)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("Cron scheduler loop error: %s", exc)
                await asyncio.sleep(self._settings.cron_poll_interval_s)

    async def _deliver_webhook(self, run: RunRecord) -> bool:
        """Deliver a terminal run completion callback to `run.webhook_url` with SSRF guard + retries."""
        url = run.webhook_url
        if not url:
            return False
        try:
            validate_mcp_url_ssrf(
                url,
                allow_private=self._settings.mcp_allow_private_urls,
            )
        except (PermissionError, ConfigurationError) as exc:
            logger.warning("Blocked webhook URL %r for run %s: %s", url, run.run_id, exc)
            get_metrics_registry().inc("harness_webhooks_delivered_total", outcome="blocked")
            return False

        payload = to_json_safe(
            {
                "event": "run.completed",
                "run_id": run.run_id,
                "thread_id": run.thread_id,
                "user_id": run.user_id,
                "graph_id": run.graph_id,
                "status": run.status,
                "result": run.result,
                "interrupts": run.interrupts,
                "error": run.error,
                "completed_at": run.completed_at.isoformat() if run.completed_at else None,
            }
        )
        headers = {
            "Content-Type": "application/json",
            "X-Harness-Run-Id": run.run_id,
            "X-Harness-Thread-Id": run.thread_id,
            "X-Harness-Status": run.status,
        }
        traceparent = (run.config or {}).get("traceparent")
        if traceparent:
            headers["traceparent"] = str(traceparent)

        client_kwargs: dict[str, Any] = {"timeout": self._settings.webhook_timeout_s}
        if self._webhook_transport is not None:
            client_kwargs["transport"] = self._webhook_transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            for attempt in range(3):
                try:
                    resp = await client.post(url, json=payload, headers=headers)
                    if 200 <= resp.status_code < 300:
                        get_metrics_registry().inc("harness_webhooks_delivered_total", outcome="success")
                        return True
                    logger.warning(
                        "Webhook POST %s for run %s returned HTTP %d (attempt %d/3).",
                        url,
                        run.run_id,
                        resp.status_code,
                        attempt + 1,
                    )
                except Exception as exc:
                    logger.warning(
                        "Webhook POST %s for run %s failed (attempt %d/3): %s",
                        url,
                        run.run_id,
                        attempt + 1,
                        exc,
                    )
                if attempt < 2:
                    await asyncio.sleep(0.25 * (2**attempt))

        get_metrics_registry().inc("harness_webhooks_delivered_total", outcome="failed")
        return False

    async def sync_mcp_from_store(self, *, event: dict[str, Any] | None = None) -> None:
        """Synchronize worker's `MCPManager` servers and agent policies with `MCPConfigStore`."""
        if not self._enable_mcp or self._mcp_manager is None or self._mcp_config_store is None:
            return
        action = str((event or {}).get("action") or "")
        target_server = (event or {}).get("server_name")

        if action == "server_removed" and target_server:
            await self._mcp_manager.remove_server(str(target_server))
            return

        if action == "tools_refreshed":
            try:
                await self._mcp_manager.refresh_tools(
                    str(target_server) if target_server else None,
                    cache_mode="refresh",
                )
            except Exception as exc:
                logger.warning("Worker MCP refresh sync error: %s", exc)
            return

        # Reconcile stored server definitions
        stored_servers = await self._mcp_config_store.list_servers()
        stored_by_name = {cfg.name: cfg for cfg in stored_servers}
        for name, cfg in stored_by_name.items():
            existing_conn = self._mcp_manager._connections.get(name)
            needs_sync = (
                existing_conn is None
                or action in ("server_added", "server_reloaded", "server_enabled", "server_disabled")
                and (not target_server or target_server == name)
            )
            if needs_sync:
                try:
                    if existing_conn is not None and action == "server_reloaded":
                        await self._mcp_manager.reload_server(name, new_config=cfg)
                    else:
                        await self._mcp_manager.add_server(cfg, connect=cfg.enabled, replace=True)
                    snap = self._mcp_manager.get_server_status(name)["health"]
                    await self._mcp_config_store.upsert_worker_health(
                        worker_id=self._worker_id,
                        server_name=name,
                        health=snap,
                    )
                except Exception as exc:
                    logger.warning("Worker %s failed to sync MCP server %r: %s", self._worker_id, name, exc)
                    try:
                        await self._mcp_config_store.upsert_worker_health(
                            worker_id=self._worker_id,
                            server_name=name,
                            health={"status": "unhealthy", "last_error": str(exc)},
                        )
                    except Exception:
                        pass

        # Reconcile stored agent policies
        stored_policies = await self._mcp_config_store.list_policies()
        if action == "policy_removed" and (event or {}).get("agent_name"):
            self._mcp_manager.access_controller.remove_policy(str(event["agent_name"]))
        for agent_name, pol in stored_policies.items():
            self._mcp_manager.set_agent_policy(agent_name, pol)

    async def _mcp_sync_listener(self) -> None:
        while not self._stopping:
            try:
                async for ev in self.pubsub_broker.subscribe_mcp_sync():
                    if self._stopping:
                        return
                    await self.sync_mcp_from_store(event=ev)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("Worker MCP sync listener error (%s); retrying in 1s.", exc)
                await asyncio.sleep(1.0)

    async def _wake_listener(self) -> None:
        while not self._stopping:
            try:
                async for _ in self.pubsub_broker.subscribe_wake():
                    self._wake_event.set()
                    if self._stopping:
                        return
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("Worker wake listener error (%s); retrying in 1s.", exc)
                await asyncio.sleep(1.0)

    async def _heartbeat_loop(self) -> None:
        while not self._stopping:
            try:
                await asyncio.sleep(self._settings.worker_heartbeat_interval_s)
                if self._stopping:
                    return
                await self.queue_store.heartbeat_worker(
                    worker_id=self._worker_id,
                    hostname=self._hostname,
                    max_jobs=self._n_jobs,
                    active_jobs=self._scheduler.total_active,
                )
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("Worker heartbeat error: %s", exc)

    async def _execute_run_wrapper(self, run: RunRecord) -> None:
        try:
            await self._execute_run(run)
        finally:
            self._running_tasks.pop(run.run_id, None)
            self._scheduler.mark_run_finished(run.run_id)
            # Wake loop immediately so a freed slot or freed thread lease picks up the next item
            self._wake_event.set()
            try:
                await self.pubsub_broker.publish_wake(run.thread_id)
            except Exception:
                pass

    async def _execute_subtask_wrapper(self, subtask: SubtaskRecord) -> None:
        tid = str(subtask.task_id)
        try:
            await self._execute_subtask(subtask)
        finally:
            self._running_subtasks.pop(tid, None)
            self._scheduler.mark_subtask_finished(tid)
            self._wake_event.set()
            try:
                await self.pubsub_broker.publish_wake(tid)
            except Exception:
                pass

    async def _execute_run(self, run: RunRecord) -> None:
        worker_id = self._worker_id
        fencing_token = run.fencing_token
        current_task = asyncio.current_task()
        lease_lost = False
        cancel_requested = False

        async def _lease_renewer() -> None:
            nonlocal lease_lost, cancel_requested
            interval = max(0.5, self._lease_ttl_s / 3.0)
            while True:
                await asyncio.sleep(interval)
                ok = await self.queue_store.renew_lease(
                    run_id=run.run_id,
                    thread_id=run.thread_id,
                    worker_id=worker_id,
                    fencing_token=fencing_token,
                    lease_ttl_s=self._lease_ttl_s,
                )
                if not ok:
                    lease_lost = True
                    logger.warning(
                        "Worker %s lost lease for run %s (fencing_token=%s); aborting execution.",
                        worker_id,
                        run.run_id,
                        fencing_token,
                    )
                    if current_task is not None and not current_task.done():
                        current_task.cancel()
                    return
                # Durable cancel fallback in case Redis Pub/Sub cancel raced before SUBSCRIBE
                latest = await self.queue_store.get_run(run.run_id, thread_id=run.thread_id)
                if latest is not None and latest.cancel_requested:
                    cancel_requested = True
                    if current_task is not None and not current_task.done():
                        current_task.cancel()
                    return

        async def _control_watcher() -> None:
            nonlocal cancel_requested
            try:
                async for msg in self.pubsub_broker.subscribe_control(run.run_id):
                    if str(msg.get("action") or "").lower() == "cancel":
                        cancel_requested = True
                        if current_task is not None and not current_task.done():
                            current_task.cancel()
                        return
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.debug("Control watcher error for run %s: %s", run.run_id, exc)

        renew_task = asyncio.create_task(_lease_renewer(), name=f"lease-{run.run_id}")
        ctrl_task = asyncio.create_task(_control_watcher(), name=f"ctrl-{run.run_id}")
        log_tokens = bind_log_context(
            run_id=run.run_id,
            thread_id=run.thread_id,
            traceparent=(run.config or {}).get("traceparent"),
        )
        get_metrics_registry().set_gauge("harness_active_jobs", self._scheduler.total_active)
        terminal_record: RunRecord | None = None

        try:
            # Close the subscribe-vs-cancel race window immediately by checking durable flag
            fresh_run = await self.queue_store.get_run(run.run_id, thread_id=run.thread_id)
            if fresh_run is not None and fresh_run.cancel_requested:
                cancel_requested = True
                raise asyncio.CancelledError("Run already flagged cancel_requested before start.")

            await self.pubsub_broker.publish_event(
                run.run_id,
                "metadata",
                {
                    "run_id": run.run_id,
                    "thread_id": run.thread_id,
                    "user_id": run.user_id,
                    "worker_id": worker_id,
                    "fencing_token": fencing_token,
                    "attempt": run.attempt,
                    "durability": run.durability,
                    "resumed_from_run_id": run.resumed_from_run_id,
                },
            )

            recursion_limit = int(
                (run.config or {}).get("recursion_limit")
                or max(25, self._settings.orchestrator_recursion_limit * 3 + 5)
            )
            run_cfg: dict[str, Any] = {
                "configurable": {
                    "thread_id": run.thread_id,
                    "user_id": run.user_id,
                    "langgraph_run_id": run.run_id,
                },
                "recursion_limit": recursion_limit,
            }
            if (run.config or {}).get("checkpoint_id"):
                run_cfg["configurable"]["checkpoint_id"] = str(run.config["checkpoint_id"])

            # Direct state-update run (from `POST /api/v1/threads/{id}/state`)
            if (run.config or {}).get("state_update_only") and isinstance(run.command, dict):
                upd_values = dict(run.command.get("update") or {})
                as_node = (run.config or {}).get("as_node")
                await self.graph.aupdate_state(run_cfg, upd_values, as_node=as_node)
                result_payload = {"state_updated": True, "updated_keys": sorted(upd_values.keys())}
                terminal_record = await self.queue_store.finish_run(
                    run_id=run.run_id,
                    thread_id=run.thread_id,
                    worker_id=worker_id,
                    fencing_token=fencing_token,
                    status="success",
                    result=result_payload,
                )
                get_metrics_registry().inc("harness_runs_completed_total", status="success")
                await self.pubsub_broker.publish_event(
                    run.run_id,
                    "end",
                    {
                        "run_id": run.run_id,
                        "thread_id": run.thread_id,
                        "status": "success",
                        "result": result_payload,
                    },
                )
                return

            graph_input = _build_graph_input(run)
            stream_modes = _resolve_stream_modes(run)
            raw_timeout = (run.config or {}).get("timeout_s")
            if raw_timeout is None:
                raw_timeout = self._settings.run_timeout_s
            run_timeout_s = float(raw_timeout) if raw_timeout is not None else None

            async def _stream_graph() -> None:
                async for item in self.graph.astream(
                    graph_input,
                    config=run_cfg,
                    stream_mode=stream_modes,  # type: ignore[arg-type]
                    durability=run.durability,
                ):
                    if lease_lost:
                        raise LeaseLostError(
                            f"Lease lost mid-stream for run {run.run_id} (fencing_token={fencing_token})."
                        )
                    if isinstance(item, tuple) and len(item) == 2:
                        ev_name, payload = item
                    else:
                        ev_name, payload = stream_modes[0], item
                    await self.pubsub_broker.publish_event(run.run_id, str(ev_name), payload)

            try:
                if run_timeout_s is not None:
                    await asyncio.wait_for(_stream_graph(), timeout=run_timeout_s)
                else:
                    await _stream_graph()
            except (asyncio.TimeoutError, TimeoutError):
                timeout_msg = f"Run exceeded timeout of {run_timeout_s or 0.0:.1f}s."
                logger.warning("Run %s timed out on worker %s: %s", run.run_id, worker_id, timeout_msg)
                terminal_record = await self.queue_store.finish_run(
                    run_id=run.run_id,
                    thread_id=run.thread_id,
                    worker_id=worker_id,
                    fencing_token=fencing_token,
                    status="timeout",
                    error=timeout_msg,
                )
                get_metrics_registry().inc("harness_runs_completed_total", status="timeout")
                if self._orchestration_manager is not None:
                    await self._orchestration_manager.cancel_parent_subtasks(
                        run.run_id,
                        reason=timeout_msg,
                    )
                await self.pubsub_broker.publish_event(
                    run.run_id,
                    "timeout",
                    {"run_id": run.run_id, "thread_id": run.thread_id, "error": timeout_msg},
                )
                await self.pubsub_broker.publish_event(
                    run.run_id,
                    "end",
                    {
                        "run_id": run.run_id,
                        "thread_id": run.thread_id,
                        "status": "timeout",
                        "error": timeout_msg,
                    },
                )
                return

            if lease_lost:
                raise LeaseLostError(
                    f"Lease lost before finalizing run {run.run_id} (fencing_token={fencing_token})."
                )

            # Inspect checkpointed state to detect interrupts vs clean completion
            snapshot = await self.graph.aget_state(run_cfg)
            interrupts = _extract_snapshot_interrupts(snapshot)
            state_values = getattr(snapshot, "values", None)
            values_dict = dict(state_values) if isinstance(state_values, dict) else {}

            if interrupts:
                if _is_waiting_for_subtasks_interrupt(interrupts):
                    await self.queue_store.park_run_for_subtasks(
                        run_id=run.run_id,
                        thread_id=run.thread_id,
                        worker_id=worker_id,
                        fencing_token=fencing_token,
                    )
                    await self.pubsub_broker.publish_event(
                        run.run_id,
                        "waiting_for_subtasks",
                        {
                            "run_id": run.run_id,
                            "thread_id": run.thread_id,
                            "status": "waiting_for_subtasks",
                            "interrupts": interrupts,
                        },
                    )
                    # Close the park-vs-complete race window in case fast subtasks finished
                    # before `park_run_for_subtasks` committed.
                    if self._orchestration_manager is not None:
                        await self._orchestration_manager.try_resume_parent_now(run.run_id)
                    return

                terminal_record = await self.queue_store.finish_run(
                    run_id=run.run_id,
                    thread_id=run.thread_id,
                    worker_id=worker_id,
                    fencing_token=fencing_token,
                    status="interrupted",
                    interrupts=interrupts,
                )
                get_metrics_registry().inc("harness_runs_completed_total", status="interrupted")
                await self.pubsub_broker.publish_event(
                    run.run_id,
                    "interrupt",
                    {
                        "run_id": run.run_id,
                        "thread_id": run.thread_id,
                        "interrupts": interrupts,
                    },
                )
                await self.pubsub_broker.publish_event(
                    run.run_id,
                    "end",
                    {
                        "run_id": run.run_id,
                        "thread_id": run.thread_id,
                        "status": "interrupted",
                        "interrupts": interrupts,
                    },
                )
                return

            messages = list(values_dict.get("messages") or [])
            files = values_dict.get("files") or {}
            live_files = {
                path: rec["content"]
                for path, rec in files.items()
                if is_live_file(rec)
            }
            todo_content = live_files.get("/todo.md", "")
            result_payload = {
                "response": _extract_final_ai_text(messages),
                "summary": str(values_dict.get("summary") or ""),
                "files_count": len(live_files),
                "todo_counts": parse_todo_counts(todo_content) if todo_content else None,
            }

            terminal_record = await self.queue_store.finish_run(
                run_id=run.run_id,
                thread_id=run.thread_id,
                worker_id=worker_id,
                fencing_token=fencing_token,
                status="success",
                result=result_payload,
            )
            get_metrics_registry().inc("harness_runs_completed_total", status="success")
            await self.pubsub_broker.publish_event(
                run.run_id,
                "end",
                {
                    "run_id": run.run_id,
                    "thread_id": run.thread_id,
                    "status": "success",
                    "result": result_payload,
                },
            )

        except LeaseLostError as exc:
            # Stale worker MUST NOT touch DB state or emit a terminal event for the new owner's run
            logger.warning("Aborting stale worker execution cleanly: %s", exc)

        except asyncio.CancelledError:
            if lease_lost:
                logger.warning(
                    "Worker %s cancelled run %s after losing lease (fencing_token=%s).",
                    worker_id,
                    run.run_id,
                    fencing_token,
                )
                return
            if cancel_requested:
                try:
                    terminal_record = await self.queue_store.finish_run(
                        run_id=run.run_id,
                        thread_id=run.thread_id,
                        worker_id=worker_id,
                        fencing_token=fencing_token,
                        status="cancelled",
                        error="Cancelled by client request.",
                    )
                    get_metrics_registry().inc("harness_runs_completed_total", status="cancelled")
                    if self._orchestration_manager is not None:
                        await self._orchestration_manager.cancel_parent_subtasks(
                            run.run_id,
                            reason="Parent run cancelled.",
                        )
                    await self.pubsub_broker.publish_event(
                        run.run_id,
                        "cancelled",
                        {"run_id": run.run_id, "thread_id": run.thread_id},
                    )
                    await self.pubsub_broker.publish_event(
                        run.run_id,
                        "end",
                        {"run_id": run.run_id, "thread_id": run.thread_id, "status": "cancelled"},
                    )
                except LeaseLostError:
                    pass
                return
            # Graceful worker shutdown: requeue so another worker container picks up the run
            await self.queue_store.release_lease(
                thread_id=run.thread_id,
                run_id=run.run_id,
                worker_id=worker_id,
                fencing_token=fencing_token,
                requeue_if_running=True,
            )
            raise

        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            if _is_transient_run_error(exc) and run.attempt < run.max_attempts:
                delay_s = self._settings.run_retry_base_delay_s * (2 ** max(0, run.attempt - 1))
                logger.warning(
                    "Transient failure on run %s (attempt %d/%d); retrying in %.2fs: %s",
                    run.run_id,
                    run.attempt,
                    run.max_attempts,
                    delay_s,
                    err_text,
                )
                try:
                    await self.queue_store.retry_run(
                        run_id=run.run_id,
                        thread_id=run.thread_id,
                        worker_id=worker_id,
                        fencing_token=fencing_token,
                        error=err_text,
                        delay_s=delay_s,
                    )
                    get_metrics_registry().inc("harness_runs_retried_total")
                    await self.pubsub_broker.publish_event(
                        run.run_id,
                        "retry",
                        {
                            "run_id": run.run_id,
                            "thread_id": run.thread_id,
                            "attempt": run.attempt,
                            "max_attempts": run.max_attempts,
                            "retry_in_s": delay_s,
                            "error": err_text,
                        },
                    )
                    return
                except LeaseLostError:
                    return

            logger.exception("Run %s failed on worker %s: %s", run.run_id, worker_id, err_text)
            try:
                terminal_record = await self.queue_store.finish_run(
                    run_id=run.run_id,
                    thread_id=run.thread_id,
                    worker_id=worker_id,
                    fencing_token=fencing_token,
                    status="error",
                    error=err_text,
                )
                get_metrics_registry().inc("harness_runs_completed_total", status="error")
                if self._orchestration_manager is not None:
                    await self._orchestration_manager.cancel_parent_subtasks(
                        run.run_id,
                        reason=f"Parent run failed: {err_text}",
                    )
                await self.pubsub_broker.publish_event(
                    run.run_id,
                    "error",
                    {"run_id": run.run_id, "thread_id": run.thread_id, "error": err_text},
                )
                await self.pubsub_broker.publish_event(
                    run.run_id,
                    "end",
                    {
                        "run_id": run.run_id,
                        "thread_id": run.thread_id,
                        "status": "error",
                        "error": err_text,
                    },
                )
            except LeaseLostError:
                pass

        finally:
            renew_task.cancel()
            ctrl_task.cancel()
            await asyncio.gather(renew_task, ctrl_task, return_exceptions=True)
            if terminal_record is not None and terminal_record.webhook_url:
                try:
                    await self._deliver_webhook(terminal_record)
                except Exception as exc:
                    logger.warning("Webhook delivery error for run %s: %s", run.run_id, exc)
            reset_log_context(log_tokens)
            try:
                await self.queue_store.release_lease(
                    thread_id=run.thread_id,
                    run_id=run.run_id,
                    worker_id=worker_id,
                    fencing_token=fencing_token,
                    requeue_if_running=False,
                )
            except Exception:
                pass

    async def _execute_subtask(self, subtask: SubtaskRecord) -> None:
        """Execute a durable subtask on its isolated `subtask_thread_id` with ack/nack + heartbeats."""
        worker_id = self._worker_id
        fencing_token = subtask.fencing_token
        tid = str(subtask.task_id)
        current_task = asyncio.current_task()
        lease_lost = False
        cancel_requested = False

        async def _subtask_heartbeat() -> None:
            nonlocal lease_lost
            interval = min(
                self._subtask_heartbeat_interval_s,
                max(0.2, self._subtask_lease_ttl_s / 3.0),
            )
            while True:
                await asyncio.sleep(interval)
                ok = await self.subtask_store.heartbeat_subtask(
                    task_id=subtask.task_id,
                    worker_id=worker_id,
                    fencing_token=fencing_token,
                    lease_ttl_s=self._subtask_lease_ttl_s,
                )
                if not ok:
                    lease_lost = True
                    logger.warning(
                        "Worker %s lost lease for subtask %s (fencing_token=%s); aborting.",
                        worker_id,
                        tid,
                        fencing_token,
                    )
                    if current_task is not None and not current_task.done():
                        current_task.cancel()
                    return

        async def _subtask_control_watcher() -> None:
            nonlocal cancel_requested
            try:
                async for msg in self.pubsub_broker.subscribe_subtask_control(tid):
                    if str(msg.get("action") or "").lower() == "cancel":
                        cancel_requested = True
                        if current_task is not None and not current_task.done():
                            current_task.cancel()
                        return
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.debug("Subtask control watcher error for %s: %s", tid, exc)

        hb_task = asyncio.create_task(_subtask_heartbeat(), name=f"subtask-hb-{tid}")
        ctrl_task = asyncio.create_task(_subtask_control_watcher(), name=f"subtask-ctrl-{tid}")
        log_tokens = bind_log_context(
            run_id=subtask.parent_run_id,
            thread_id=subtask.parent_thread_id,
            task_id=tid,
        )
        ev_tokens = bind_event_context(
            task_id=tid,
            role=subtask.agent_type,
            batch_id=subtask.batch_id,
            ns=("subagent", subtask.agent_type, tid),
        )

        try:
            spec = self._subagent_registry.get(subtask.agent_type)
            if spec is None:
                available = ", ".join(self._subagent_registry.names())
                raise ValueError(
                    f"Unknown subagent_type {subtask.agent_type!r}. Available: {available}."
                )

            raw_in = subtask.input if isinstance(subtask.input, dict) else {}
            description = str(raw_in.get("description") or "").strip()
            if not description:
                raise ValueError("Subtask description cannot be empty.")
            context_files = list(raw_in.get("context_files") or [])
            output_path = str(raw_in.get("output_path") or "")
            tool_call_id = str(raw_in.get("tool_call_id") or tid)
            user_id = str(raw_in.get("user_id") or "default_user")
            base_files = merge_files(raw_in.get("base_files"), None)
            followup_messages = list(raw_in.get("followup_messages") or [])

            sub_payload = SubTask(
                task_id=tid,
                tool_call_id=tool_call_id,
                subagent_type=subtask.agent_type,
                description=description,
                context_files=context_files,
                output_path=output_path,
                base_files=base_files,
            )

            sub_interrupts: list[dict[str, Any]] = []
            # Invariant 2: ALWAYS run on isolated `subtask_thread_id`, NEVER `parent_thread_id`.
            if isinstance(spec, CompiledSubAgentSpec):
                sub_cfg: dict[str, Any] = {
                    "configurable": {
                        "thread_id": subtask.subtask_thread_id,
                        "user_id": user_id,
                    },
                    "recursion_limit": max(25, self._settings.worker_recursion_limit * 3 + 5),
                }
                if followup_messages and spec.followup_mapper is not None and hasattr(spec.runnable, "aget_state"):
                    prior_snap = await spec.runnable.aget_state(sub_cfg)
                    prior_vals = dict(getattr(prior_snap, "values", None) or {})
                    compiled_input = dict(spec.followup_mapper(followup_messages[-1], prior_vals))
                elif followup_messages:
                    compiled_input = {"messages": [HumanMessage(content=followup_messages[-1])]}
                else:
                    compiled_input = await build_compiled_subagent_input(spec, sub_payload)

                if hasattr(spec.runnable, "ainvoke"):
                    final_state = await asyncio.wait_for(
                        spec.runnable.ainvoke(compiled_input, config=sub_cfg),
                        timeout=self._settings.worker_timeout_s,
                    )
                else:
                    final_state = await _run_sync_runnable_with_timeout(
                        spec.runnable,
                        compiled_input,
                        sub_cfg,
                        timeout_s=self._settings.worker_timeout_s,
                    )

                if isinstance(final_state, dict) and final_state.get("__interrupt__"):
                    sub_interrupts = [
                        {
                            "id": str(getattr(it, "id", "") or ""),
                            "value": to_json_safe(getattr(it, "value", it)),
                        }
                        for it in final_state["__interrupt__"]
                    ]
                elif hasattr(spec.runnable, "aget_state"):
                    try:
                        snap = await spec.runnable.aget_state(sub_cfg)
                        sub_interrupts = _extract_snapshot_interrupts(snap)
                    except Exception:
                        pass

                summary, structured, delta = extract_compiled_subagent_output(
                    spec,
                    final_state,
                    task_id=tid,
                    confine_writes=self._settings.worker_confine_to_work_dir,
                    allowed_output_path=output_path or None,
                )
                if not sub_interrupts and isinstance(final_state, dict) and final_state.get("status") == "error":
                    raise ValueError(
                        str(final_state.get("execution_error") or summary or "Compiled sub-agent failed.")
                    )
            else:
                if self._worker_graph is None:
                    self._worker_graph = build_worker_graph(
                        settings=self._settings,
                        subagent_registry=self._subagent_registry,
                        model_resolver=self._model_resolver,
                        checkpointer=self._checkpointer,
                        memory_manager=self._memory_manager,
                        mcp_manager=self._mcp_manager,
                        emit_events=True,
                    )
                max_steps = spec.max_steps or self._settings.worker_recursion_limit
                sub_cfg = {
                    "configurable": {
                        "thread_id": subtask.subtask_thread_id,
                        "user_id": user_id,
                    },
                    "recursion_limit": max(25, max_steps * 3 + 5),
                }

                # Check durable checkpoint on `subtask_thread_id` for crash-idempotent resume or follow-up steering
                existing_state = await self._worker_graph.aget_state(sub_cfg)
                existing_vals = dict(getattr(existing_state, "values", None) or {})
                existing_next = tuple(getattr(existing_state, "next", None) or ())

                stream_input: Any
                if followup_messages and existing_vals.get("messages"):
                    prior_msgs = list(existing_vals.get("messages") or [])
                    repaired = patch_dangling_tool_calls(prior_msgs)
                    extra_tools = [m for m in repaired[len(prior_msgs):] if getattr(m, "type", "") == "tool"]
                    stream_input = {
                        "messages": [*extra_tools, HumanMessage(content=followup_messages[-1])],
                        "steps": 0,
                        "max_steps": max_steps,
                    }
                elif existing_vals.get("final_summary") and not existing_next:
                    stream_input = None
                elif existing_vals.get("messages") and existing_next:
                    stream_input = None
                else:
                    stream_input = await build_worker_initial_input(
                        sub_payload,
                        max_steps=max_steps,
                    )

                if existing_vals.get("final_summary") and not existing_next and not followup_messages:
                    final_state = existing_vals
                else:
                    async def _stream_worker() -> None:
                        async for item in self._worker_graph.astream(  # type: ignore[union-attr]
                            stream_input,
                            config=sub_cfg,
                            stream_mode=["updates", "custom"],
                        ):
                            if lease_lost:
                                raise SubtaskLeaseLostError(
                                    f"Lease lost mid-stream for subtask {tid}."
                                )
                            if isinstance(item, tuple) and len(item) == 2:
                                mode_name, chunk_payload = item
                                if mode_name == "custom":
                                    try:
                                        await self.pubsub_broker.publish_event(
                                            subtask.parent_run_id,
                                            "subtask_progress",
                                            {
                                                "task_id": tid,
                                                "agent_type": subtask.agent_type,
                                                "event": chunk_payload,
                                            },
                                        )
                                    except Exception:
                                        pass

                    await asyncio.wait_for(_stream_worker(), timeout=self._settings.worker_timeout_s)
                    post_snap = await self._worker_graph.aget_state(sub_cfg)
                    sub_interrupts = _extract_snapshot_interrupts(post_snap)
                    final_state = dict(getattr(post_snap, "values", None) or {})

                delta = merge_files(final_state.get("delta"), None)
                summary = str(final_state.get("final_summary") or "")
                structured = final_state.get("structured")

            if lease_lost:
                raise SubtaskLeaseLostError(
                    f"Lease lost before acking subtask {tid} (fencing_token={fencing_token})."
                )

            if sub_interrupts:
                waiting_rec = await self.subtask_store.mark_subtask_waiting(
                    task_id=subtask.task_id,
                    worker_id=worker_id,
                    fencing_token=fencing_token,
                    interrupts=sub_interrupts,
                    partial_result={
                        "task_id": tid,
                        "subagent_type": subtask.agent_type,
                        "subtask_thread_id": subtask.subtask_thread_id,
                        "files_changed": sorted(delta.keys()),
                        "delta": delta,
                    },
                )
                try:
                    await self.pubsub_broker.publish_event(
                        subtask.parent_run_id,
                        "subtask_interrupted",
                        {
                            "task_id": tid,
                            "subtask_thread_id": subtask.subtask_thread_id,
                            "agent_type": subtask.agent_type,
                            "status": waiting_rec.status,
                            "interrupts": sub_interrupts,
                        },
                    )
                except Exception:
                    pass
                return

            result_payload = {
                "task_id": tid,
                "subagent_type": subtask.agent_type,
                "subtask_thread_id": subtask.subtask_thread_id,
                "summary": summary,
                "structured": structured,
                "files_changed": sorted(delta.keys()),
                "delta": delta,
            }
            acked = await self.subtask_store.ack_subtask(
                task_id=subtask.task_id,
                worker_id=worker_id,
                fencing_token=fencing_token,
                result=result_payload,
            )
            get_metrics_registry().inc("harness_subtasks_completed_total", status="success")
            if self._orchestration_manager is not None:
                await self._orchestration_manager.handle_subtask_terminal(acked)

        except SubtaskLeaseLostError as exc:
            # Stale worker MUST NOT touch DB state or overwrite the newer worker's result
            logger.warning("Aborting stale worker subtask execution cleanly: %s", exc)

        except asyncio.CancelledError:
            if lease_lost:
                logger.warning(
                    "Worker %s cancelled subtask %s after losing lease (fencing_token=%s).",
                    worker_id,
                    tid,
                    fencing_token,
                )
                return
            if cancel_requested:
                try:
                    cancelled_rec = await self.subtask_store.mark_cancelled_by_worker(
                        task_id=subtask.task_id,
                        worker_id=worker_id,
                        fencing_token=fencing_token,
                        reason="Cancelled by parent run.",
                    )
                    if self._orchestration_manager is not None:
                        await self._orchestration_manager.handle_subtask_terminal(cancelled_rec)
                except SubtaskLeaseLostError:
                    pass
                return
            # Graceful worker shutdown: release subtask back to pending for another worker
            try:
                await self.subtask_store.release_subtask_for_shutdown(
                    task_id=subtask.task_id,
                    worker_id=worker_id,
                    fencing_token=fencing_token,
                )
            except Exception:
                pass
            raise

        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            retryable = self._subtask_retry_policy.is_retryable_exception(exc)
            logger.warning(
                "Subtask %s (parent=%s, attempt=%d/%d, retryable=%s) failed on worker %s: %s",
                tid,
                subtask.parent_run_id,
                subtask.attempt,
                subtask.max_attempts,
                retryable,
                worker_id,
                err_text,
            )
            try:
                rec, is_terminal = await self.subtask_store.nack_subtask(
                    task_id=subtask.task_id,
                    worker_id=worker_id,
                    fencing_token=fencing_token,
                    error=err_text,
                    retryable=retryable,
                    retry_policy=self._subtask_retry_policy,
                )
                if is_terminal:
                    get_metrics_registry().inc("harness_subtasks_completed_total", status="error")
                    if self._orchestration_manager is not None:
                        await self._orchestration_manager.handle_subtask_terminal(rec)
                else:
                    get_metrics_registry().inc("harness_subtask_retries_total")
                    if rec.available_at <= utc_now():
                        await self.pubsub_broker.publish_wake(tid)
            except SubtaskLeaseLostError:
                pass

        finally:
            reset_event_context(ev_tokens)
            reset_log_context(log_tokens)
            hb_task.cancel()
            ctrl_task.cancel()
            await asyncio.gather(hb_task, ctrl_task, return_exceptions=True)


async def _run_worker_cli() -> None:
    settings = Settings()
    if settings.log_json:
        configure_json_logging()
    else:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
    worker = QueueWorker(settings=settings)
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, worker.request_stop)
        except NotImplementedError:
            pass

    async with worker:
        logger.info(
            "Harness QueueWorker %s started (N_JOBS_PER_WORKER=%d, lease_ttl=%.1fs).",
            worker.worker_id,
            worker.n_jobs_per_worker,
            settings.queue_lease_ttl_s,
        )
        await worker.run_forever()
    logger.info("Harness QueueWorker %s shut down cleanly.", worker.worker_id)


def main() -> None:
    """CLI entry point for running a Queue Worker container (`python -m harness.agent_server.worker`)."""
    asyncio.run(_run_worker_cli())


if __name__ == "__main__":
    main()
