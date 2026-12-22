"""Comprehensive async pytest suite for Durable Async Sub-Agent Orchestration.

Verifies all five architectural invariants:
1. No Worker Pool Deadlock (parent checkpoints -> waiting_for_subtasks -> releases slot & lease).
2. Isolated Sub-Agent Threads (`subtask_thread_id != parent_thread_id` with own checkpoints).
3. Idempotent Spawning, Explicit Ack/Nack, Fencing Tokens, & Crash Recovery Retries.
4. Atomic Single-Resume Guarantee under simultaneous sibling completion races.
5. Accurate Dual-Level Concurrency (`N_JOBS_PER_WORKER` + `MAX_SUBAGENTS_PER_RUN`).
6. DAG dependency ordering, cycle rejection, upstream failure cascade, and cascading cancellation.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from harness.agent_server import (
    SUBTASK_COMPLETED_CHANNEL,
    AgentServerRuntime,
    DAGCycleError,
    InMemoryPubSubBroker,
    InMemoryQueueStore,
    InMemorySubtaskStore,
    QueueWorker,
    SubtaskDispatcher,
    SubtaskLeaseLostError,
    SubtaskOrchestrationManager,
    SubtaskRecoverySweeper,
    SubtaskRetryPolicy,
    SubtaskSpecInput,
    create_app,
    validate_subtask_dag,
)
from harness.core.settings import Settings
from harness.state import make_file_entry
from harness.subagents.registry import CompiledSubAgentSpec, SubAgentRegistry
from harness.tools.registry import ToolRegistry


class _ParentOrchestratorModel(BaseChatModel):
    """Scripted parent orchestrator LLM that dispatches `task` tool calls on Turn 1 and synthesizes on Turn 2."""

    tool_calls_turn1: list[dict[str, Any]]
    turn_counter: list[int]
    observed_tool_messages: list[str]

    @property
    def _llm_type(self) -> str:
        return "scripted_parent_orchestrator"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _ParentOrchestratorModel:
        del tools, kwargs
        return _ParentOrchestratorModel.model_construct(
            tool_calls_turn1=self.tool_calls_turn1,
            turn_counter=self.turn_counter,
            observed_tool_messages=self.observed_tool_messages,
        )

    def _generate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        if not tool_msgs:
            self.turn_counter[0] += 1
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content="", tool_calls=list(self.tool_calls_turn1))
                    )
                ]
            )
        for tm in tool_msgs:
            self.observed_tool_messages.append(str(tm.content))
        self.turn_counter[0] += 1
        summary = f"Aggregated {len(tool_msgs)} subtask result(s)."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=summary))])

    async def _agenerate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class _SubagentEchoModel(BaseChatModel):
    """Lightweight sub-agent LLM that sleeps briefly and returns a deterministic summary."""

    delay_s: float = 0.05
    call_log: list[str]
    active_counter: list[int]
    peak_counter: list[int]

    @property
    def _llm_type(self) -> str:
        return "scripted_subagent_echo"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _SubagentEchoModel:
        del tools, kwargs
        return _SubagentEchoModel.model_construct(
            delay_s=self.delay_s,
            call_log=self.call_log,
            active_counter=self.active_counter,
            peak_counter=self.peak_counter,
        )

    def _generate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        text = str(getattr(messages[-1], "content", ""))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"Subagent completed: {text[:80]}"))])

    async def _agenerate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.active_counter[0] += 1
        self.peak_counter[0] = max(self.peak_counter[0], self.active_counter[0])
        try:
            text = str(getattr(messages[-1], "content", ""))
            self.call_log.append(text[:60])
            if self.delay_s > 0:
                await asyncio.sleep(self.delay_s)
            return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        finally:
            self.active_counter[0] -= 1


def _test_settings(**overrides: Any) -> Settings:
    base = dict(
        _env_file=None,
        agent_server_backend="memory",
        memory_backend="memory",
        memory_embedding_model=None,
        queue_poll_interval_s=0.05,
        subtask_recovery_interval_s=0.1,
        subtask_lease_ttl_s=5.0,
        subtask_heartbeat_interval_s=0.5,
        mcp_health_check_interval_s=0.0,
        worker_shutdown_grace_s=2.0,
    )
    base.update(overrides)
    return Settings(**base)


async def _wait_for_run_status(
    queue_store: InMemoryQueueStore,
    run_id: str,
    target_statuses: set[str],
    *,
    timeout_s: float = 8.0,
) -> Any:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        run = await queue_store.get_run(run_id)
        if run is not None and run.status in target_statuses:
            return run
        await asyncio.sleep(0.02)
    last = await queue_store.get_run(run_id)
    raise AssertionError(
        f"Timed out waiting for run {run_id} to enter {target_statuses}; last={last.status if last else None}"
    )


# ---------------------------------------------------------------------------
# 1. Parallel Sub-Agents, Zero Worker Pool Deadlock, & Isolated Threads
# ---------------------------------------------------------------------------


async def test_no_worker_pool_deadlock_on_single_slot_and_isolated_threads() -> None:
    """With N_JOBS_PER_WORKER=1, parent parks, frees its slot + thread lease, children run on isolated threads, and parent auto-resumes."""
    settings = _test_settings(n_jobs_per_worker=1, max_subagents_per_run=5)
    queue_store = InMemoryQueueStore()
    subtask_store = InMemorySubtaskStore()
    broker = InMemoryPubSubBroker(resumable_ttl_s=120)
    checkpointer = MemorySaver()
    mem_store = InMemoryStore()

    observed_tool_msgs: list[str] = []
    parent_llm = _ParentOrchestratorModel.model_construct(
        tool_calls_turn1=[
            {
                "id": "tc_sub_1",
                "name": "task",
                "args": {
                    "subagent_type": "researcher",
                    "description": "Research topic Alpha",
                    "idempotency_key": "alpha",
                },
            },
            {
                "id": "tc_sub_2",
                "name": "task",
                "args": {
                    "subagent_type": "general-purpose",
                    "description": "Summarize topic Beta",
                    "idempotency_key": "beta",
                },
            },
        ],
        turn_counter=[0],
        observed_tool_messages=observed_tool_msgs,
    )

    subagent_calls: list[str] = []
    sub_llm = _SubagentEchoModel.model_construct(
        delay_s=0.04,
        call_log=subagent_calls,
        active_counter=[0],
        peak_counter=[0],
    )

    def _model_resolver(model_id: str) -> BaseChatModel:
        if model_id == settings.orchestrator_model:
            return parent_llm
        return sub_llm

    worker = QueueWorker(
        settings=settings,
        n_jobs_per_worker=1,
        max_subagents_per_run=5,
        queue_store=queue_store,
        subtask_store=subtask_store,
        pubsub_broker=broker,
        checkpointer=checkpointer,
        store=mem_store,
        model_resolver=_model_resolver,
        enable_mcp=False,
    )

    await worker.startup()
    loop_task = asyncio.create_task(worker.run_forever())
    try:
        run, _ = await queue_store.create_run(
            thread_id="thread_parent_single_slot",
            user_id="user_1",
            input_data={"message": "Fan out alpha and beta"},
        )
        await broker.publish_wake(run.run_id)

        finished = await _wait_for_run_status(queue_store, run.run_id, {"success", "error"})
        assert finished.status == "success", f"Unexpected error: {finished.error}"
        assert finished.result is not None
        assert "Aggregated 2 subtask result(s)." in finished.result["response"]
        assert len(observed_tool_msgs) == 2

        # Verify both subtasks ran on isolated subtask_thread_ids with their own checkpoints
        subtasks = await subtask_store.list_subtasks_for_parent(run.run_id)
        assert len(subtasks) == 2
        assert all(st.status == "success" for st in subtasks)
        assert all(st.acked_at is not None for st in subtasks)
        assert all(st.parent_thread_id == "thread_parent_single_slot" for st in subtasks)
        assert len({st.subtask_thread_id for st in subtasks}) == 2
        for st in subtasks:
            assert st.subtask_thread_id != "thread_parent_single_slot"
            cp = await checkpointer.aget_tuple({"configurable": {"thread_id": st.subtask_thread_id}})
            assert cp is not None, f"Missing isolated checkpoint for {st.subtask_thread_id}"

        # Verify worker respected N_JOBS_PER_WORKER=1 without ever deadlocking
        assert worker.max_observed_concurrency == 1

        # Verify parent SSE replay buffer shows park -> subtask updates -> final end
        events = await broker.get_buffered_events(run.run_id)
        ev_names = [e.event for e in events]
        assert "waiting_for_subtasks" in ev_names
        assert ev_names.count("subtask") == 2
        assert ev_names[-1] == "end"
    finally:
        worker.request_stop()
        await loop_task
        await worker.shutdown()


async def test_parallel_subagent_execution_not_blocked_by_parent_thread_lease() -> None:
    """Multiple subtasks for the same parent execute in true parallel on isolated threads while parent is parked."""
    settings = _test_settings(n_jobs_per_worker=4, max_subagents_per_run=4)
    queue_store = InMemoryQueueStore()
    subtask_store = InMemorySubtaskStore()
    broker = InMemoryPubSubBroker()
    checkpointer = MemorySaver()
    mem_store = InMemoryStore()

    tool_reg = ToolRegistry(include_delegation=False)
    sub_reg = SubAgentRegistry(tool_registry=tool_reg)
    tool_reg.register_delegation_tools(sub_reg)

    active = 0
    peak_parallel = 0
    seen_threads: set[str] = set()
    all_entered = asyncio.Event()

    async def _parallel_subagent(inp: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        nonlocal active, peak_parallel
        tid = config["configurable"]["thread_id"]
        seen_threads.add(tid)
        active += 1
        peak_parallel = max(peak_parallel, active)
        if active >= 3:
            all_entered.set()
        try:
            # Wait briefly so all 3 overlap concurrently
            try:
                await asyncio.wait_for(all_entered.wait(), timeout=1.5)
            except (asyncio.TimeoutError, TimeoutError):
                pass
            label = inp["description"]
            return {
                "final_summary": f"done:{label}",
                "delta": {
                    f"/work/out_{label}.txt": make_file_entry(f"result-{label}", writer="parallel_worker")
                },
            }
        finally:
            active -= 1

    sub_reg.register(
        CompiledSubAgentSpec(
            name="parallel_worker",
            description="Test parallel compiled sub-agent.",
            runnable=RunnableLambda(_parallel_subagent),
            input_mapper=lambda task: {"description": task["description"]},
        )
    )

    parent_llm = _ParentOrchestratorModel.model_construct(
        tool_calls_turn1=[
            {
                "id": f"tc_p{i}",
                "name": "task",
                "args": {
                    "subagent_type": "parallel_worker",
                    "description": f"job_{i}",
                    "idempotency_key": f"job_{i}",
                },
            }
            for i in range(3)
        ],
        turn_counter=[0],
        observed_tool_messages=[],
    )

    worker = QueueWorker(
        settings=settings,
        n_jobs_per_worker=4,
        max_subagents_per_run=4,
        queue_store=queue_store,
        subtask_store=subtask_store,
        pubsub_broker=broker,
        checkpointer=checkpointer,
        store=mem_store,
        tool_registry=tool_reg,
        subagent_registry=sub_reg,
        model_resolver=parent_llm,
        enable_mcp=False,
    )

    await worker.startup()
    loop_task = asyncio.create_task(worker.run_forever())
    try:
        run, _ = await queue_store.create_run(
            thread_id="thread_parallel_parent",
            user_id="user_1",
            input_data={"message": "Run 3 jobs in parallel"},
        )
        await broker.publish_wake(run.run_id)

        finished = await _wait_for_run_status(queue_store, run.run_id, {"success", "error"})
        assert finished.status == "success", f"Unexpected error: {finished.error}"
        assert peak_parallel == 3, f"Expected 3 subtasks running concurrently, saw peak={peak_parallel}"
        assert len(seen_threads) == 3
        assert "thread_parallel_parent" not in seen_threads

        # Verify VFS deltas produced by all 3 subtasks were merged back into parent state
        parent_state = await worker.graph.aget_state(
            {"configurable": {"thread_id": "thread_parallel_parent"}}
        )
        parent_files = parent_state.values.get("files") or {}
        for i in range(3):
            assert f"/work/out_job_{i}.txt" in parent_files
    finally:
        worker.request_stop()
        await loop_task
        await worker.shutdown()


# ---------------------------------------------------------------------------
# 2. DAG Dependency Ordering, Cycle Rejection, & Upstream Failure Cascading
# ---------------------------------------------------------------------------


async def test_dag_cycle_rejection_and_missing_dependency_validation() -> None:
    """Cyclic or unknown `depends_on` graphs raise `DAGCycleError` and insert zero subtasks."""
    store = InMemorySubtaskStore()
    broker = InMemoryPubSubBroker()
    dispatcher = SubtaskDispatcher(subtask_store=store, pubsub_broker=broker)

    # Self-loop
    with pytest.raises(DAGCycleError):
        validate_subtask_dag(
            [SubtaskSpecInput(agent_type="researcher", idempotency_key="a", depends_on=["a"])]
        )

    # 3-node cycle A -> B -> C -> A
    cyclic_specs = [
        SubtaskSpecInput(agent_type="researcher", idempotency_key="a", depends_on=["c"]),
        SubtaskSpecInput(agent_type="researcher", idempotency_key="b", depends_on=["a"]),
        SubtaskSpecInput(agent_type="researcher", idempotency_key="c", depends_on=["b"]),
    ]
    with pytest.raises(DAGCycleError):
        await dispatcher.dispatch_subtasks(
            parent_run_id="run_cycle",
            parent_thread_id="th_cycle",
            specs=cyclic_specs,
        )
    assert await store.list_subtasks_for_parent("run_cycle") == []

    # Unknown dependency reference
    with pytest.raises(DAGCycleError):
        await dispatcher.dispatch_subtasks(
            parent_run_id="run_missing_dep",
            parent_thread_id="th_missing",
            specs=[
                SubtaskSpecInput(
                    agent_type="researcher",
                    idempotency_key="step2",
                    depends_on=["nonexistent_step"],
                )
            ],
        )
    assert await store.list_subtasks_for_parent("run_missing_dep") == []


async def test_dag_diamond_execution_ordering_and_upstream_failure_cascade() -> None:
    """Diamond DAG `A -> {B, C} -> D` executes strictly in topological order; upstream failure cascades cleanly."""
    settings = _test_settings(n_jobs_per_worker=4, max_subagents_per_run=4)
    queue_store = InMemoryQueueStore()
    subtask_store = InMemorySubtaskStore()
    broker = InMemoryPubSubBroker()
    checkpointer = MemorySaver()
    mem_store = InMemoryStore()

    tool_reg = ToolRegistry(include_delegation=False)
    sub_reg = SubAgentRegistry(tool_registry=tool_reg)
    tool_reg.register_delegation_tools(sub_reg)

    execution_order: list[str] = []

    async def _dag_runner(inp: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        del config
        node = inp["description"]
        execution_order.append(f"start:{node}")
        await asyncio.sleep(0.03)
        if node == "FAIL_ME":
            raise ValueError("deterministic_upstream_failure")
        execution_order.append(f"end:{node}")
        return {"final_summary": f"ok:{node}"}

    sub_reg.register(
        CompiledSubAgentSpec(
            name="dag_node",
            description="DAG test node.",
            runnable=RunnableLambda(_dag_runner),
            input_mapper=lambda task: {"description": task["description"]},
        )
    )

    parent_llm = _ParentOrchestratorModel.model_construct(
        tool_calls_turn1=[
            {
                "id": "tc_a",
                "name": "task",
                "args": {"subagent_type": "dag_node", "description": "A", "idempotency_key": "A"},
            },
            {
                "id": "tc_b",
                "name": "task",
                "args": {
                    "subagent_type": "dag_node",
                    "description": "B",
                    "idempotency_key": "B",
                    "depends_on": ["A"],
                },
            },
            {
                "id": "tc_c",
                "name": "task",
                "args": {
                    "subagent_type": "dag_node",
                    "description": "C",
                    "idempotency_key": "C",
                    "depends_on": ["A"],
                },
            },
            {
                "id": "tc_d",
                "name": "task",
                "args": {
                    "subagent_type": "dag_node",
                    "description": "D",
                    "idempotency_key": "D",
                    "depends_on": ["B", "C"],
                },
            },
        ],
        turn_counter=[0],
        observed_tool_messages=[],
    )

    worker = QueueWorker(
        settings=settings,
        n_jobs_per_worker=4,
        max_subagents_per_run=4,
        queue_store=queue_store,
        subtask_store=subtask_store,
        pubsub_broker=broker,
        checkpointer=checkpointer,
        store=mem_store,
        tool_registry=tool_reg,
        subagent_registry=sub_reg,
        model_resolver=parent_llm,
        enable_mcp=False,
    )

    await worker.startup()
    loop_task = asyncio.create_task(worker.run_forever())
    try:
        # Part 1: Diamond DAG succeeds in strict topological order
        run, _ = await queue_store.create_run(
            thread_id="thread_dag_diamond",
            user_id="user_1",
            input_data={"message": "Execute diamond DAG"},
        )
        await broker.publish_wake(run.run_id)
        finished = await _wait_for_run_status(queue_store, run.run_id, {"success", "error"})
        assert finished.status == "success", f"Unexpected error: {finished.error}"

        assert execution_order.index("end:A") < execution_order.index("start:B")
        assert execution_order.index("end:A") < execution_order.index("start:C")
        assert execution_order.index("end:B") < execution_order.index("start:D")
        assert execution_order.index("end:C") < execution_order.index("start:D")

        # Part 2: Upstream permanent failure cascades to downstream blocked nodes and auto-resumes parent
        fail_run, _ = await queue_store.create_run(
            thread_id="thread_dag_fail",
            user_id="user_1",
            input_data={"message": "Failure cascade test"},
        )
        claimed = await queue_store.claim_next_run(worker_id="manual_w", lease_ttl_s=30.0)
        # Wait: loop_task may pick up fail_run automatically; test directly via dispatcher on a fresh parked run
        del claimed
        fail_parent, _ = await queue_store.create_run(
            thread_id="thread_dag_fail_direct",
            user_id="user_1",
            input_data={"message": "parked"},
            after_seconds=3600.0,  # prevent worker from auto-claiming parent before we park it
        )
        # Manually transition fail_parent to waiting_for_subtasks via store API
        fail_parent_row = queue_store._runs[fail_parent.run_id]
        fail_parent_row.status = "waiting_for_subtasks"

        assert worker.subtask_dispatcher is not None
        enqueued = await worker.subtask_dispatcher.dispatch_subtasks(
            parent_run_id=fail_parent.run_id,
            parent_thread_id=fail_parent.thread_id,
            specs=[
                SubtaskSpecInput(
                    agent_type="dag_node",
                    idempotency_key="upstream_fail",
                    input={"description": "FAIL_ME"},
                    max_attempts=1,
                ),
                SubtaskSpecInput(
                    agent_type="dag_node",
                    idempotency_key="downstream_blocked",
                    depends_on=["upstream_fail"],
                    input={"description": "SHOULD_NOT_RUN"},
                ),
            ],
        )
        assert enqueued[0].status == "pending"
        assert enqueued[1].status == "blocked"

        # Wait for fail_parent to be atomically re-enqueued -> claimed/finished (or pending)
        deadline = asyncio.get_running_loop().time() + 5.0
        while asyncio.get_running_loop().time() < deadline:
            sts = await subtask_store.list_subtasks_for_parent(fail_parent.run_id)
            by_key = {s.idempotency_key: s for s in sts}
            if (
                by_key["upstream_fail"].status == "error"
                and by_key["downstream_blocked"].status == "cancelled"
            ):
                break
            await asyncio.sleep(0.02)

        sts = {s.idempotency_key: s for s in await subtask_store.list_subtasks_for_parent(fail_parent.run_id)}
        assert sts["upstream_fail"].status == "error"
        assert sts["downstream_blocked"].status == "cancelled"
        assert "start:SHOULD_NOT_RUN" not in execution_order
        resumed_parent = await queue_store.get_run(fail_parent.run_id)
        assert resumed_parent is not None
        assert resumed_parent.status != "waiting_for_subtasks"
    finally:
        worker.request_stop()
        await loop_task
        await worker.shutdown()


# ---------------------------------------------------------------------------
# 3. Dual-Level Concurrency Limits (MAX_SUBAGENTS_PER_RUN + N_JOBS_PER_WORKER)
# ---------------------------------------------------------------------------


async def test_max_subagents_per_run_and_worker_slot_cap_without_double_counting() -> None:
    """Enforces MAX_SUBAGENTS_PER_RUN across multiple workers AND unified N_JOBS_PER_WORKER per worker."""
    settings = _test_settings(n_jobs_per_worker=4, max_subagents_per_run=2)
    queue_store = InMemoryQueueStore()
    subtask_store = InMemorySubtaskStore()
    broker = InMemoryPubSubBroker()
    checkpointer = MemorySaver()
    mem_store = InMemoryStore()

    tool_reg = ToolRegistry(include_delegation=False)
    sub_reg = SubAgentRegistry(tool_registry=tool_reg)
    tool_reg.register_delegation_tools(sub_reg)

    live_count = 0
    peak_for_parent = 0

    async def _bounded_subagent(inp: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        nonlocal live_count, peak_for_parent
        del config
        live_count += 1
        peak_for_parent = max(peak_for_parent, live_count)
        try:
            await asyncio.sleep(0.06)
            return {"final_summary": f"done:{inp['description']}"}
        finally:
            live_count -= 1

    sub_reg.register(
        CompiledSubAgentSpec(
            name="bounded_worker",
            description="Concurrency-tracked sub-agent.",
            runnable=RunnableLambda(_bounded_subagent),
            input_mapper=lambda task: {"description": task["description"]},
        )
    )

    parent_llm = _ParentOrchestratorModel.model_construct(
        tool_calls_turn1=[
            {
                "id": f"tc_c{i}",
                "name": "task",
                "args": {
                    "subagent_type": "bounded_worker",
                    "description": f"item_{i}",
                    "idempotency_key": f"item_{i}",
                },
            }
            for i in range(6)
        ],
        turn_counter=[0],
        observed_tool_messages=[],
    )

    # Two independent workers with 4 slots each (8 total slots) sharing MAX_SUBAGENTS_PER_RUN=2
    w1 = QueueWorker(
        settings=settings,
        worker_id="worker_cap_1",
        n_jobs_per_worker=4,
        max_subagents_per_run=2,
        queue_store=queue_store,
        subtask_store=subtask_store,
        pubsub_broker=broker,
        checkpointer=checkpointer,
        store=mem_store,
        tool_registry=tool_reg,
        subagent_registry=sub_reg,
        model_resolver=parent_llm,
        enable_mcp=False,
    )
    w2 = QueueWorker(
        settings=settings,
        worker_id="worker_cap_2",
        n_jobs_per_worker=4,
        max_subagents_per_run=2,
        queue_store=queue_store,
        subtask_store=subtask_store,
        pubsub_broker=broker,
        checkpointer=checkpointer,
        store=mem_store,
        tool_registry=tool_reg,
        subagent_registry=sub_reg,
        model_resolver=parent_llm,
        enable_mcp=False,
    )

    await w1.startup()
    await w2.startup()
    t1 = asyncio.create_task(w1.run_forever())
    t2 = asyncio.create_task(w2.run_forever())
    try:
        run, _ = await queue_store.create_run(
            thread_id="thread_cap_parent",
            user_id="user_1",
            input_data={"message": "Run 6 bounded subtasks"},
        )
        await broker.publish_wake(run.run_id)
        finished = await _wait_for_run_status(queue_store, run.run_id, {"success", "error"})
        assert finished.status == "success", f"Unexpected error: {finished.error}"
        assert peak_for_parent == 2, f"Expected peak concurrency capped at 2, saw {peak_for_parent}"
        assert w1.max_observed_concurrency <= 4
        assert w2.max_observed_concurrency <= 4
    finally:
        w1.request_stop()
        w2.request_stop()
        await asyncio.gather(t1, t2)
        await w1.shutdown()
        await w2.shutdown()


# ---------------------------------------------------------------------------
# 4. Mid-Execution Worker Crash Recovery, Fencing Tokens, Retries, & Idempotency
# ---------------------------------------------------------------------------


async def test_crash_recovery_preserves_succeeded_sibling_blocks_stale_worker_and_is_idempotent() -> None:
    """Crash recovery reclaims only expired subtasks, never re-runs succeeded siblings, blocks stale fencing tokens, and handles idempotent replay."""
    queue_store = InMemoryQueueStore()
    subtask_store = InMemorySubtaskStore()
    broker = InMemoryPubSubBroker()
    manager = SubtaskOrchestrationManager(
        queue_store=queue_store,
        subtask_store=subtask_store,
        pubsub_broker=broker,
    )
    retry_policy = SubtaskRetryPolicy(max_attempts=3, base_delay_s=0.0, max_delay_s=0.0, jitter_ratio=0.0)
    sweeper = SubtaskRecoverySweeper(
        subtask_store=subtask_store,
        orchestration_manager=manager,
        pubsub_broker=broker,
        retry_policy=retry_policy,
    )
    dispatcher = SubtaskDispatcher(subtask_store=subtask_store, pubsub_broker=broker)

    # Create and park parent run
    parent, _ = await queue_store.create_run(
        thread_id="thread_crash_rec",
        user_id="user_1",
        input_data={"message": "crash recovery"},
    )
    claimed_parent = await queue_store.claim_next_run(worker_id="w_parent", lease_ttl_s=30.0)
    assert claimed_parent is not None
    await queue_store.park_run_for_subtasks(
        run_id=parent.run_id,
        thread_id=parent.thread_id,
        worker_id="w_parent",
        fencing_token=claimed_parent.fencing_token,
    )

    specs = [
        SubtaskSpecInput(
            agent_type="researcher",
            idempotency_key="good_sibling",
            input={"description": "succeeds once"},
        ),
        SubtaskSpecInput(
            agent_type="researcher",
            idempotency_key="crashed_sibling",
            input={"description": "worker crashes mid-flight"},
        ),
    ]
    batch1 = await dispatcher.dispatch_subtasks(
        parent_run_id=parent.run_id,
        parent_thread_id=parent.thread_id,
        specs=specs,
    )
    assert len(batch1) == 2

    # Idempotent replay (e.g. parent crashed right after enqueueing): MUST reuse exact same rows!
    batch2 = await dispatcher.dispatch_subtasks(
        parent_run_id=parent.run_id,
        parent_thread_id=parent.thread_id,
        specs=specs,
    )
    assert [r.task_id for r in batch2] == [r.task_id for r in batch1]
    assert len(await subtask_store.list_subtasks_for_parent(parent.run_id)) == 2

    # Claim both subtasks on worker_dead
    st1 = await subtask_store.claim_next_subtask(worker_id="worker_dead", lease_ttl_s=0.05)
    st2 = await subtask_store.claim_next_subtask(worker_id="worker_dead", lease_ttl_s=0.05)
    assert st1 is not None and st2 is not None
    by_key = {st1.idempotency_key: st1, st2.idempotency_key: st2}
    good = by_key["good_sibling"]
    crashed = by_key["crashed_sibling"]

    # `good_sibling` succeeds and is explicitly ACKed
    acked_good = await subtask_store.ack_subtask(
        task_id=good.task_id,
        worker_id="worker_dead",
        fencing_token=good.fencing_token,
        result={"summary": "good done", "delta": {}},
    )
    resumed_yet = await manager.handle_subtask_terminal(acked_good)
    assert resumed_yet is None  # crashed_sibling still running

    # Simulate `worker_dead` crashing while executing `crashed_sibling` (0.05s lease expires!)
    await asyncio.sleep(0.07)

    rescheduled, perm_failed = await sweeper.sweep_once()
    assert perm_failed == []
    assert [r.task_id for r in rescheduled] == [crashed.task_id]
    assert rescheduled[0].status == "pending"
    assert rescheduled[0].attempt == 1

    # Verify `good_sibling` was NEVER touched or reset
    good_after = await subtask_store.get_subtask(good.task_id)
    assert good_after is not None
    assert good_after.status == "success"
    assert good_after.attempt == 1

    # `worker_healthy` claims `crashed_sibling` with bumped fencing_token=2
    reclaimed = await subtask_store.claim_next_subtask(worker_id="worker_healthy", lease_ttl_s=30.0)
    assert reclaimed is not None
    assert reclaimed.task_id == crashed.task_id
    assert reclaimed.attempt == 2
    assert reclaimed.fencing_token == crashed.fencing_token + 1

    # Stale `worker_dead` wakes up with old fencing_token=1 -> MUST BE REJECTED!
    assert (
        await subtask_store.heartbeat_subtask(
            task_id=crashed.task_id,
            worker_id="worker_dead",
            fencing_token=crashed.fencing_token,
        )
        is False
    )
    with pytest.raises(SubtaskLeaseLostError):
        await subtask_store.ack_subtask(
            task_id=crashed.task_id,
            worker_id="worker_dead",
            fencing_token=crashed.fencing_token,
            result={"summary": "CORRUPT_STALE_WRITE"},
        )
    with pytest.raises(SubtaskLeaseLostError):
        await subtask_store.nack_subtask(
            task_id=crashed.task_id,
            worker_id="worker_dead",
            fencing_token=crashed.fencing_token,
            error="stale error",
        )

    # Healthy worker ACKs `crashed_sibling` -> parent auto-resumes!
    acked_recovered = await subtask_store.ack_subtask(
        task_id=reclaimed.task_id,
        worker_id="worker_healthy",
        fencing_token=reclaimed.fencing_token,
        result={"summary": "recovered cleanly", "delta": {}},
    )
    resumed_parent = await manager.handle_subtask_terminal(acked_recovered)
    assert resumed_parent is not None
    assert resumed_parent.status == "pending"
    assert resumed_parent.command is not None
    assert resumed_parent.command["resume"]["succeeded"] == 2
    summaries = {e["idempotency_key"]: e["summary"] for e in resumed_parent.command["resume"]["results"]}
    assert summaries["good_sibling"] == "good done"
    assert summaries["crashed_sibling"] == "recovered cleanly"


async def test_retry_policy_exhaustion_and_non_retryable_errors() -> None:
    """Retryable errors retry up to `max_attempts`; non-retryable errors fail permanently on attempt 1."""
    subtask_store = InMemorySubtaskStore()
    policy = SubtaskRetryPolicy(max_attempts=2, base_delay_s=0.0, max_delay_s=0.0, jitter_ratio=0.0)

    assert policy.is_retryable_exception(TimeoutError("transient")) is True
    assert policy.is_retryable_exception(PermissionError("denied")) is False
    assert policy.is_retryable_exception(ValueError("bad input")) is False

    records = await subtask_store.enqueue_batch(
        parent_run_id="run_retry_policy",
        parent_thread_id="th_retry",
        specs=[
            SubtaskSpecInput(agent_type="researcher", idempotency_key="transient_task", max_attempts=2),
            SubtaskSpecInput(agent_type="researcher", idempotency_key="perm_task", max_attempts=3),
        ],
    )
    by_key = {r.idempotency_key: r for r in records}

    # Claim both and map by idempotency_key (tie-breaking on identical timestamps uses UUID)
    claimed_a = await subtask_store.claim_next_subtask(worker_id="w1")
    claimed_b = await subtask_store.claim_next_subtask(worker_id="w1")
    assert claimed_a is not None and claimed_b is not None
    claimed_by_key = {claimed_a.idempotency_key: claimed_a, claimed_b.idempotency_key: claimed_b}

    # Transient task: attempt 1 -> rescheduled; attempt 2 -> permanent error
    c1 = claimed_by_key["transient_task"]
    assert c1.task_id == by_key["transient_task"].task_id
    r1, is_term1 = await subtask_store.nack_subtask(
        task_id=c1.task_id,
        worker_id="w1",
        fencing_token=c1.fencing_token,
        error="TimeoutError: transient 1",
        retryable=True,
        retry_policy=policy,
    )
    assert is_term1 is False and r1.status == "pending"

    # Non-retryable task: attempt 1 -> permanent error immediately (no wasted retries)
    c_perm = claimed_by_key["perm_task"]
    assert c_perm.task_id == by_key["perm_task"].task_id
    r_perm, is_term_perm = await subtask_store.nack_subtask(
        task_id=c_perm.task_id,
        worker_id="w1",
        fencing_token=c_perm.fencing_token,
        error="PermissionError: denied",
        retryable=False,
        retry_policy=policy,
    )
    assert is_term_perm is True and r_perm.status == "error" and r_perm.attempt == 1

    # Transient task attempt 2 -> exhausted max_attempts=2 -> permanent error
    c2 = await subtask_store.claim_next_subtask(worker_id="w1")
    assert c2 is not None and c2.task_id == by_key["transient_task"].task_id and c2.attempt == 2
    r2, is_term2 = await subtask_store.nack_subtask(
        task_id=c2.task_id,
        worker_id="w1",
        fencing_token=c2.fencing_token,
        error="TimeoutError: transient 2",
        retryable=True,
        retry_policy=policy,
    )
    assert is_term2 is True and r2.status == "error"


# ---------------------------------------------------------------------------
# 5. Concurrent Completion Race Condition (Atomic Single-Resume Guarantee)
# ---------------------------------------------------------------------------


async def test_concurrent_subtask_completion_race_resumes_parent_exactly_once() -> None:
    """When 5 sibling subtasks finish simultaneously, parent transitions `waiting_for_subtasks -> pending` EXACTLY ONCE."""
    queue_store = InMemoryQueueStore()
    subtask_store = InMemorySubtaskStore()
    broker = InMemoryPubSubBroker()
    manager = SubtaskOrchestrationManager(
        queue_store=queue_store,
        subtask_store=subtask_store,
        pubsub_broker=broker,
    )

    parent, _ = await queue_store.create_run(
        thread_id="thread_race_parent",
        user_id="user_1",
        input_data={"message": "race test"},
    )
    claimed_parent = await queue_store.claim_next_run(worker_id="w_parent", lease_ttl_s=30.0)
    assert claimed_parent is not None
    await queue_store.park_run_for_subtasks(
        run_id=parent.run_id,
        thread_id=parent.thread_id,
        worker_id="w_parent",
        fencing_token=claimed_parent.fencing_token,
    )

    specs = [
        SubtaskSpecInput(
            agent_type="researcher",
            idempotency_key=f"race_{i}",
            input={"description": f"race task {i}", "tool_call_id": f"tc_race_{i}"},
        )
        for i in range(5)
    ]
    await subtask_store.enqueue_batch(
        parent_run_id=parent.run_id,
        parent_thread_id=parent.thread_id,
        specs=specs,
    )

    claimed_subtasks = []
    for i in range(5):
        st = await subtask_store.claim_next_subtask(
            worker_id=f"w_{i}",
            max_subagents_per_run=5,
        )
        assert st is not None
        claimed_subtasks.append(st)

    # Subscribe to `harness:subtask:completed` events to verify all 5 broadcast
    subtask_events: list[dict[str, Any]] = []
    ready_sub = asyncio.Event()

    async def _collect_subtask_events() -> None:
        ready_sub.set()
        async for ev in broker.subscribe_subtask_events():
            subtask_events.append(ev)
            if len(subtask_events) >= 5:
                return

    collector = asyncio.create_task(_collect_subtask_events())
    await ready_sub.wait()
    await asyncio.sleep(0.01)

    # Spy on actual parent transitions
    requeue_successes = 0
    orig_requeue = queue_store.requeue_waiting_parent

    async def _counted_requeue(*, run_id: str, command: dict[str, Any]) -> Any:
        nonlocal requeue_successes
        res = await orig_requeue(run_id=run_id, command=command)
        if res is not None:
            requeue_successes += 1
        return res

    queue_store.requeue_waiting_parent = _counted_requeue  # type: ignore[method-assign]

    # Synchronize all 5 completions to collide on the exact same tick!
    barrier = asyncio.Event()

    async def _finish_simultaneously(st: Any) -> Any:
        await barrier.wait()
        acked = await subtask_store.ack_subtask(
            task_id=st.task_id,
            worker_id=st.worker_id,
            fencing_token=st.fencing_token,
            result={"summary": f"done {st.idempotency_key}", "delta": {}},
        )
        return await manager.handle_subtask_terminal(acked)

    tasks = [asyncio.create_task(_finish_simultaneously(st)) for st in claimed_subtasks]
    await asyncio.sleep(0.01)
    barrier.set()
    resume_results = await asyncio.gather(*tasks)

    non_none_resumes = [r for r in resume_results if r is not None]
    assert len(non_none_resumes) == 1, f"Expected exactly 1 atomic resume, got {len(non_none_resumes)}"
    assert requeue_successes == 1

    final_parent = await queue_store.get_run(parent.run_id)
    assert final_parent is not None
    assert final_parent.status == "pending"
    assert final_parent.command is not None
    assert final_parent.command["resume"]["total"] == 5
    assert final_parent.command["resume"]["succeeded"] == 5

    await asyncio.wait_for(collector, timeout=2.0)
    assert len(subtask_events) == 5
    assert all(ev["parent_run_id"] == parent.run_id for ev in subtask_events)
    assert SUBTASK_COMPLETED_CHANNEL == "harness:subtask:completed"


# ---------------------------------------------------------------------------
# 6. Parent-to-Child Cascading Cancellation (API + Active Worker Signal)
# ---------------------------------------------------------------------------


async def test_parent_cancel_cascades_to_running_pending_and_blocked_subtasks() -> None:
    """Cancelling a `waiting_for_subtasks` parent cancels running, pending, and blocked subtasks and aborts active workers."""
    settings = _test_settings(n_jobs_per_worker=4, max_subagents_per_run=1)
    queue_store = InMemoryQueueStore()
    subtask_store = InMemorySubtaskStore()
    broker = InMemoryPubSubBroker()
    checkpointer = MemorySaver()
    mem_store = InMemoryStore()

    tool_reg = ToolRegistry(include_delegation=False)
    sub_reg = SubAgentRegistry(tool_registry=tool_reg)
    tool_reg.register_delegation_tools(sub_reg)

    running_started = asyncio.Event()
    running_aborted = asyncio.Event()
    running_completed = False

    async def _slow_cancellable_subagent(inp: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        nonlocal running_completed
        del inp, config
        running_started.set()
        try:
            await asyncio.sleep(10.0)
            running_completed = True
            return {"final_summary": "should never finish"}
        except asyncio.CancelledError:
            running_aborted.set()
            raise

    sub_reg.register(
        CompiledSubAgentSpec(
            name="slow_worker",
            description="Long-running cancellable sub-agent.",
            runnable=RunnableLambda(_slow_cancellable_subagent),
            input_mapper=lambda task: {"description": task["description"]},
        )
    )

    parent_llm = _ParentOrchestratorModel.model_construct(
        tool_calls_turn1=[
            {
                "id": "tc_slow_1",
                "name": "task",
                "args": {
                    "subagent_type": "slow_worker",
                    "description": "running task",
                    "idempotency_key": "s_running",
                },
            },
            {
                "id": "tc_slow_2",
                "name": "task",
                "args": {
                    "subagent_type": "slow_worker",
                    "description": "pending queued task (gated by MAX_SUBAGENTS_PER_RUN=1)",
                    "idempotency_key": "s_pending",
                },
            },
            {
                "id": "tc_slow_3",
                "name": "task",
                "args": {
                    "subagent_type": "slow_worker",
                    "description": "blocked dependent task",
                    "idempotency_key": "s_blocked",
                    "depends_on": ["s_running"],
                },
            },
        ],
        turn_counter=[0],
        observed_tool_messages=[],
    )

    api_runtime = AgentServerRuntime(
        settings=settings,
        queue_store=queue_store,
        subtask_store=subtask_store,
        pubsub_broker=broker,
        checkpointer=checkpointer,
        enable_persistence=False,
        enable_mcp=False,
    )
    app = create_app(runtime=api_runtime)
    await api_runtime.startup()

    worker = QueueWorker(
        settings=settings,
        n_jobs_per_worker=4,
        max_subagents_per_run=1,
        queue_store=queue_store,
        subtask_store=subtask_store,
        pubsub_broker=broker,
        checkpointer=checkpointer,
        store=mem_store,
        tool_registry=tool_reg,
        subagent_registry=sub_reg,
        model_resolver=parent_llm,
        enable_mcp=False,
    )
    await worker.startup()
    loop_task = asyncio.create_task(worker.run_forever())

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            resp = await client.post(
                "/api/v1/threads/thread_cancel_cascade/runs",
                json={"user_id": "user_1", "message": "Start slow subtasks"},
            )
            assert resp.status_code == 201
            run_id = resp.json()["run_id"]

            # Wait until parent is parked AND first subtask is actively executing in the worker
            await _wait_for_run_status(queue_store, run_id, {"waiting_for_subtasks"})
            await asyncio.wait_for(running_started.wait(), timeout=3.0)

            # Confirm states before cancel: 1 running, 1 pending, 1 blocked
            before = await client.get(f"/api/v1/threads/thread_cancel_cascade/runs/{run_id}/subtasks")
            assert before.status_code == 200
            by_key_before = {st["idempotency_key"]: st["status"] for st in before.json()}
            assert by_key_before["s_blocked"] == "blocked"
            assert sorted(by_key_before.values()) == ["blocked", "pending", "running"]

            # Trigger parent cancel via API
            cancel_resp = await client.post(
                f"/api/v1/threads/thread_cancel_cascade/runs/{run_id}/cancel"
            )
            assert cancel_resp.status_code == 200
            assert cancel_resp.json()["status"] == "cancelled"

            # Active worker MUST abort cleanly via `subtask_control_channel`
            await asyncio.wait_for(running_aborted.wait(), timeout=3.0)
            assert running_completed is False

            # All 3 subtasks (running, pending, blocked) must be `cancelled`
            after = await client.get(f"/api/v1/threads/thread_cancel_cascade/runs/{run_id}/subtasks")
            assert after.status_code == 200
            by_key_after = {st["idempotency_key"]: st["status"] for st in after.json()}
            assert by_key_after == {
                "s_running": "cancelled",
                "s_pending": "cancelled",
                "s_blocked": "cancelled",
            }

            # Wait briefly for worker slot to release
            deadline = asyncio.get_running_loop().time() + 2.0
            while worker.active_jobs > 0 and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.02)
            assert worker.active_jobs == 0
    finally:
        worker.request_stop()
        await loop_task
        await worker.shutdown()
        await api_runtime.shutdown()


# ---------------------------------------------------------------------------
# 7. End-to-End Worker Transient Retry & Multi-Wave Fan-Out
# ---------------------------------------------------------------------------


async def test_worker_end_to_end_transient_retry_and_parent_auto_resume() -> None:
    """QueueWorker retries transient subtask failure via nack backoff and resumes parent on attempt 2."""
    settings = _test_settings(
        n_jobs_per_worker=2,
        max_subagents_per_run=2,
        subtask_max_attempts=3,
        subtask_retry_base_delay_s=0.05,
        subtask_retry_max_delay_s=0.2,
    )
    queue_store = InMemoryQueueStore()
    subtask_store = InMemorySubtaskStore()
    broker = InMemoryPubSubBroker()
    checkpointer = MemorySaver()
    mem_store = InMemoryStore()

    tool_reg = ToolRegistry(include_delegation=False)
    sub_reg = SubAgentRegistry(tool_registry=tool_reg)
    tool_reg.register_delegation_tools(sub_reg)

    attempts_seen = 0

    async def _flaky_subagent(inp: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        nonlocal attempts_seen
        del config
        attempts_seen += 1
        if attempts_seen == 1:
            raise ConnectionError("transient network blip")
        return {"final_summary": f"succeeded on attempt {attempts_seen} for {inp['description']}"}

    sub_reg.register(
        CompiledSubAgentSpec(
            name="flaky_worker",
            description="Fails once transiently then succeeds.",
            runnable=RunnableLambda(_flaky_subagent),
            input_mapper=lambda task: {"description": task["description"]},
        )
    )

    parent_llm = _ParentOrchestratorModel.model_construct(
        tool_calls_turn1=[
            {
                "id": "tc_flaky",
                "name": "task",
                "args": {
                    "subagent_type": "flaky_worker",
                    "description": "flaky job",
                    "idempotency_key": "flaky_1",
                },
            }
        ],
        turn_counter=[0],
        observed_tool_messages=[],
    )

    worker = QueueWorker(
        settings=settings,
        n_jobs_per_worker=2,
        max_subagents_per_run=2,
        queue_store=queue_store,
        subtask_store=subtask_store,
        pubsub_broker=broker,
        checkpointer=checkpointer,
        store=mem_store,
        tool_registry=tool_reg,
        subagent_registry=sub_reg,
        model_resolver=parent_llm,
        subtask_retry_policy=SubtaskRetryPolicy(
            max_attempts=3,
            base_delay_s=0.02,
            max_delay_s=0.1,
            jitter_ratio=0.0,
        ),
        enable_mcp=False,
    )

    await worker.startup()
    loop_task = asyncio.create_task(worker.run_forever())
    try:
        run, _ = await queue_store.create_run(
            thread_id="thread_flaky_retry",
            user_id="user_1",
            input_data={"message": "Run flaky subtask"},
        )
        await broker.publish_wake(run.run_id)
        finished = await _wait_for_run_status(queue_store, run.run_id, {"success", "error"})
        assert finished.status == "success", f"Unexpected error: {finished.error}"
        assert attempts_seen == 2
        subtasks = await subtask_store.list_subtasks_for_parent(run.run_id)
        assert len(subtasks) == 1
        assert subtasks[0].status == "success"
        assert subtasks[0].attempt == 2
    finally:
        worker.request_stop()
        await loop_task
        await worker.shutdown()


class _MultiWaveOrchestratorModel(BaseChatModel):
    """Emits Wave 1 subtasks on Turn 1, Wave 2 subtasks on Turn 2, and final answer on Turn 3."""

    wave_calls: list[int]

    @property
    def _llm_type(self) -> str:
        return "multi_wave_orchestrator"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _MultiWaveOrchestratorModel:
        del tools, kwargs
        return _MultiWaveOrchestratorModel.model_construct(wave_calls=self.wave_calls)

    def _generate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        if len(tool_msgs) == 0:
            self.wave_calls.append(1)
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "tc_w1",
                                    "name": "task",
                                    "args": {
                                        "subagent_type": "wave_worker",
                                        "description": "wave1_task",
                                        "idempotency_key": "wave1_task",
                                    },
                                }
                            ],
                        )
                    )
                ]
            )
        if len(tool_msgs) == 1:
            self.wave_calls.append(2)
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "tc_w2",
                                    "name": "task",
                                    "args": {
                                        "subagent_type": "wave_worker",
                                        "description": "wave2_task",
                                        "idempotency_key": "wave2_task",
                                    },
                                }
                            ],
                        )
                    )
                ]
            )
        self.wave_calls.append(3)
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(content=f"Completed 2 waves ({len(tool_msgs)} total tool results).")
                )
            ]
        )

    async def _agenerate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


async def test_multi_wave_subtask_fanout_in_single_parent_run() -> None:
    """A single parent run can park and resume across multiple sequential waves of durable subtasks."""
    settings = _test_settings(n_jobs_per_worker=1, max_subagents_per_run=2)
    queue_store = InMemoryQueueStore()
    subtask_store = InMemorySubtaskStore()
    broker = InMemoryPubSubBroker()
    checkpointer = MemorySaver()
    mem_store = InMemoryStore()

    tool_reg = ToolRegistry(include_delegation=False)
    sub_reg = SubAgentRegistry(tool_registry=tool_reg)
    tool_reg.register_delegation_tools(sub_reg)

    async def _wave_subagent(inp: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        del config
        return {"final_summary": f"wave_done:{inp['description']}"}

    sub_reg.register(
        CompiledSubAgentSpec(
            name="wave_worker",
            description="Multi-wave test sub-agent.",
            runnable=RunnableLambda(_wave_subagent),
            input_mapper=lambda task: {"description": task["description"]},
        )
    )

    wave_calls: list[int] = []
    parent_llm = _MultiWaveOrchestratorModel.model_construct(wave_calls=wave_calls)

    worker = QueueWorker(
        settings=settings,
        n_jobs_per_worker=1,
        max_subagents_per_run=2,
        queue_store=queue_store,
        subtask_store=subtask_store,
        pubsub_broker=broker,
        checkpointer=checkpointer,
        store=mem_store,
        tool_registry=tool_reg,
        subagent_registry=sub_reg,
        model_resolver=parent_llm,
        enable_mcp=False,
    )

    await worker.startup()
    loop_task = asyncio.create_task(worker.run_forever())
    try:
        run, _ = await queue_store.create_run(
            thread_id="thread_multi_wave",
            user_id="user_1",
            input_data={"message": "Execute two sequential waves"},
        )
        await broker.publish_wake(run.run_id)
        finished = await _wait_for_run_status(queue_store, run.run_id, {"success", "error"})
        assert finished.status == "success", f"Unexpected error: {finished.error}"
        assert wave_calls == [1, 2, 3]
        assert finished.result is not None
        assert "Completed 2 waves" in finished.result["response"]
        subtasks = await subtask_store.list_subtasks_for_parent(run.run_id)
        assert len(subtasks) == 2
        assert all(st.status == "success" for st in subtasks)
    finally:
        worker.request_stop()
        await loop_task
        await worker.shutdown()
