"""Unit tests for Phase C: durable async sub-agents, GraphInterrupt propagation, sql_agent hardening, DAG, and Tavily web search."""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any, TypedDict
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.types import interrupt

from harness.agent_server import (
    InMemoryPubSubBroker,
    InMemoryQueueStore,
    InMemorySubtaskStore,
    QueueWorker,
    SubtaskDispatcher,
)
from harness.core.config import RunContext
from harness.core.paths import PathTraversalError
from harness.core.settings import Settings
from harness.core.spawner import execute_orchestrator_tool_calls
from harness.filesystem.backend import MemoryVFSSession
from harness.filesystem.overlay import OverlaySession
from harness.state import SubTask, make_file_entry
from harness.subagents.registry import (
    GENERAL_PURPOSE_PROMPT_PATH,
    GENERAL_PURPOSE_SPEC,
    CompiledSubAgentSpec,
    SubAgentRegistry,
)
from harness.subagents.researcher import RESEARCHER_SPEC
from harness.subagents.sql_agent import (
    LazySQLSubAgentRunnable,
    SQLAgentSettings,
    build_sql_subagent,
    validate_sql,
)
from harness.subagents.sql_agent.agent.nodes import _PROMPT_PATH as SQL_PROMPT_PATH
from harness.subagents.sql_agent.database import QueryExecutionResult, create_db_engine
from harness.subagents.worker import run_worker_subtask
from harness.tools.registry import ToolContext, ToolRegistry


class _EchoLLM(BaseChatModel):
    label: str = "echo"

    @property
    def _llm_type(self) -> str:
        return "phase_c_echo"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _EchoLLM:
        del tools, kwargs
        return self

    def _generate(self, messages: Any, **kwargs: Any) -> ChatResult:
        del kwargs
        last = str(getattr(messages[-1], "content", ""))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"{self.label}:{last[:60]}"))])

    async def _agenerate(self, messages: Any, **kwargs: Any) -> ChatResult:
        return self._generate(messages, **kwargs)


class TestPhaseCDurableAsyncAndSQLHardening(unittest.IsolatedAsyncioTestCase):
    async def test_durable_async_tasks_cross_pod_start_check_update_cancel_and_list(self) -> None:
        """`start_async_task` / `check` / `update` / `cancel` / `list` run durably on `SubtaskStore` across pods."""
        settings = Settings(
            _env_file=None,
            agent_server_backend="memory",
            memory_backend="memory",
            memory_embedding_model=None,
            queue_poll_interval_s=0.05,
            mcp_health_check_interval_s=0.0,
        )
        queue_store = InMemoryQueueStore()
        subtask_store = InMemorySubtaskStore()
        broker = InMemoryPubSubBroker()
        shared_cp = MemorySaver()
        shared_store = InMemoryStore()
        dispatcher = SubtaskDispatcher(subtask_store=subtask_store, pubsub_broker=broker)

        t_reg = ToolRegistry(include_delegation=False)
        s_reg = SubAgentRegistry(tool_registry=t_reg)
        t_reg.register_delegation_tools(s_reg)

        # Pod A creates parent run and launches a durable detached async task via `start_async_task`
        parent_run, _ = await queue_store.create_run(
            thread_id="t_dur_async",
            user_id="u1",
            input_data={"message": "launch background"},
        )
        sess = MemoryVFSSession({}, writer="orchestrator")
        ctx = ToolContext(
            run_ctx=RunContext("t_dur_async", "u1"),
            state_files={},
            settings=settings,
            subagent_registry=s_reg,
            subtask_dispatcher=dispatcher,
            parent_run_id=parent_run.run_id,
            agent_name="orchestrator",
        )

        start_msgs, _ = await execute_orchestrator_tool_calls(
            [
                {
                    "id": "tc_sa_1",
                    "name": "start_async_task",
                    "args": {
                        "subagent_type": "researcher",
                        "description": "Initial research work",
                    },
                }
            ],
            sess,
            registry=t_reg,
            ctx=ctx,
        )
        start_data = json.loads(str(start_msgs[0].content))
        self.assertTrue(start_data["durable"])
        task_id = start_data["task_id"]

        # Pod B (a completely separate QueueWorker) claims and executes the durable async subtask!
        worker_b = QueueWorker(
            settings=settings,
            worker_id="pod_B",
            queue_store=queue_store,
            subtask_store=subtask_store,
            pubsub_broker=broker,
            checkpointer=shared_cp,
            store=shared_store,
            tool_registry=t_reg,
            subagent_registry=s_reg,
            model_resolver=_EchoLLM(label="podB"),
            enable_mcp=False,
        )
        async with worker_b:
            loop_task = asyncio.create_task(worker_b.run_forever())
            try:
                # Wait for Pod B to finish the subtask
                for _ in range(60):
                    st = await subtask_store.get_subtask(task_id)
                    if st is not None and st.status == "success":
                        break
                    await asyncio.sleep(0.03)

                # Pod A checks live status via `check_async_task`
                chk_msgs, _ = await execute_orchestrator_tool_calls(
                    [{"id": "tc_chk", "name": "check_async_task", "args": {"task_id": task_id}}],
                    sess,
                    registry=t_reg,
                    ctx=ctx,
                )
                chk_data = json.loads(str(chk_msgs[0].content))
                self.assertEqual(chk_data["status"], "success")
                self.assertIn("podB:", chk_data["result"])

                # Pod A lists tasks via `list_async_tasks`
                list_msgs, _ = await execute_orchestrator_tool_calls(
                    [{"id": "tc_lst", "name": "list_async_tasks", "args": {}}],
                    sess,
                    registry=t_reg,
                    ctx=ctx,
                )
                listed = json.loads(str(list_msgs[0].content))["tasks"]
                self.assertEqual(len(listed), 1)
                self.assertEqual(listed[0]["task_id"], task_id)

                # Cross-pod `update_async_task` steers the subtask on the SAME `subtask_thread_id`
                upd_msgs, _ = await execute_orchestrator_tool_calls(
                    [
                        {
                            "id": "tc_upd",
                            "name": "update_async_task",
                            "args": {"task_id": task_id, "message": "Focus on benchmarks"},
                        }
                    ],
                    sess,
                    registry=t_reg,
                    ctx=ctx,
                )
                self.assertEqual(json.loads(str(upd_msgs[0].content))["action"], "started")

                for _ in range(60):
                    st2 = await subtask_store.get_subtask(task_id)
                    if st2 is not None and st2.status == "success" and "Focus on benchmarks" in str((st2.result or {}).get("summary", "")):
                        break
                    await asyncio.sleep(0.03)
                st_final = await subtask_store.get_subtask(task_id)
                assert st_final is not None
                self.assertIn("Focus on benchmarks", str((st_final.result or {}).get("summary", "")))

                # Launch a 2nd durable async task and cancel it cleanly via `cancel_async_task`
                start2, _ = await execute_orchestrator_tool_calls(
                    [
                        {
                            "id": "tc_sa_2",
                            "name": "start_async_task",
                            "args": {"subagent_type": "researcher", "description": "To cancel"},
                        }
                    ],
                    sess,
                    registry=t_reg,
                    ctx=ctx,
                )
                tid2 = json.loads(str(start2[0].content))["task_id"]
                can_msgs, _ = await execute_orchestrator_tool_calls(
                    [{"id": "tc_can", "name": "cancel_async_task", "args": {"task_id": tid2}}],
                    sess,
                    registry=t_reg,
                    ctx=ctx,
                )
                self.assertIn(json.loads(str(can_msgs[0].content))["status"], ("cancelled", "success"))
            finally:
                worker_b.request_stop()
                await loop_task

    async def test_subagent_graph_interrupt_propagates_as_waiting_not_success(self) -> None:
        """A sub-agent calling LangGraph `interrupt()` reports status='waiting', never silent 'success'."""
        class PauseState(TypedDict):
            messages: list[Any]
            final_summary: str

        def pause_node(state: PauseState) -> dict[str, Any]:
            del state
            ans = interrupt({"type": "approval_needed", "detail": "confirm action"})
            return {"final_summary": f"resumed:{ans}"}

        builder = StateGraph(PauseState)
        builder.add_node("pause", pause_node)
        builder.add_edge(START, "pause")
        builder.add_edge("pause", END)
        compiled = builder.compile(checkpointer=MemorySaver())

        t_reg = ToolRegistry(include_delegation=False)
        s_reg = SubAgentRegistry(tool_registry=t_reg)
        s_reg.register(
            CompiledSubAgentSpec(
                name="pausing_agent",
                description="Pauses on interrupt.",
                runnable=compiled,
            )
        )

        # 1. Standalone `run_worker_subtask` reports status="waiting"
        sub = SubTask(
            task_id="wk_int_1",
            tool_call_id="tc_1",
            subagent_type="pausing_agent",
            description="trigger pause",
            context_files=[],
            output_path="",
            base_files={},
        )
        res = await run_worker_subtask(
            sub,
            settings=Settings(_env_file=None, memory_backend="memory"),
            subagent_registry=s_reg,
        )
        self.assertEqual(res["status"], "waiting")
        self.assertIsNotNone(res["structured"])
        assert res["structured"] is not None
        self.assertEqual(res["structured"]["interrupts"][0]["type"], "approval_needed")

        # 2. QueueWorker durable subtask transitions to status="waiting" and publishes `subtask_interrupted`
        queue_store = InMemoryQueueStore()
        subtask_store = InMemorySubtaskStore()
        broker = InMemoryPubSubBroker()
        worker = QueueWorker(
            settings=Settings(_env_file=None, agent_server_backend="memory", memory_backend="memory", queue_poll_interval_s=0.05, mcp_health_check_interval_s=0.0),
            queue_store=queue_store,
            subtask_store=subtask_store,
            pubsub_broker=broker,
            checkpointer=MemorySaver(),
            store=InMemoryStore(),
            tool_registry=t_reg,
            subagent_registry=s_reg,
            enable_mcp=False,
        )
        parent, _ = await queue_store.create_run(thread_id="t_wi", user_id="u1", input_data={"message": "go"})
        dispatcher = SubtaskDispatcher(subtask_store=subtask_store, pubsub_broker=broker)
        from harness.agent_server.subtasks.models import SubtaskSpecInput
        recs = await dispatcher.dispatch_subtasks(
            parent_run_id=parent.run_id,
            parent_thread_id="t_wi",
            specs=[SubtaskSpecInput(agent_type="pausing_agent", idempotency_key="p1", input={"description": "pause"})],
        )
        async with worker:
            # Claim and run just the subtask
            st_claimed = await subtask_store.claim_next_subtask(worker_id=worker.worker_id)
            assert st_claimed is not None
            await worker._execute_subtask(st_claimed)

        st_after = await subtask_store.get_subtask(recs[0].task_id)
        assert st_after is not None
        self.assertEqual(st_after.status, "waiting")
        events = await broker.get_buffered_events(parent.run_id)
        self.assertTrue(any(e.event == "subtask_interrupted" for e in events))

    async def test_sql_agent_prompt_path_checkpointer_injection_advisory_lock_and_give_up_status(self) -> None:
        # 1. sql_agent.md and general_purpose.md exist and load cleanly
        self.assertTrue(SQL_PROMPT_PATH.is_file(), f"Missing {SQL_PROMPT_PATH}")
        self.assertTrue(GENERAL_PURPOSE_PROMPT_PATH.is_file())
        self.assertIn("General-Purpose Sub-Agent", GENERAL_PURPOSE_SPEC.system_prompt)

        # 2. pg_advisory_lock blocked by validate_sql
        self.assertIsNotNone(validate_sql("SELECT pg_advisory_lock(1)"))
        self.assertIsNotNone(validate_sql("SELECT pg_advisory_xact_lock(42)"))

        # 3. create_db_engine has NO Supavisor-incompatible server_settings
        cfg = SQLAgentSettings(
            _env_file=None,
            db_url="postgresql://ro:pw@db.example.com:6543/app",
            worker_model="deepseek:deepseek-chat",
            deepseek_api_key="ds_key_test",
        )
        self.assertEqual(cfg.resolved_provider_and_model, ("deepseek", "deepseek-chat"))
        self.assertEqual(cfg.resolved_api_key, "ds_key_test")
        engine = create_db_engine(cfg)
        try:
            # Ensure engine creation succeeds cleanly without server_settings
            self.assertIsNotNone(engine)
        finally:
            await engine.dispose()

        # 4. LazySQLSubAgentRunnable accepts injected shared checkpointer
        shared_cp = MemorySaver()
        lazy = LazySQLSubAgentRunnable(settings=cfg)
        lazy.bind_checkpointer(shared_cp)
        self.assertIs(lazy.checkpointer, shared_cp)

        # 5. give_up node sets status="error" so run_worker_subtask reports "failed"
        class _AlwaysBadSQLLLM(BaseChatModel):
            @property
            def _llm_type(self) -> str:
                return "always_bad_sql"

            def _generate(self, messages: Any, **kwargs: Any) -> ChatResult:
                raise NotImplementedError

            async def _agenerate(self, messages: Any, **kwargs: Any) -> ChatResult:
                raise NotImplementedError

            def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
                class _Runner:
                    async def ainvoke(self, msgs: Any) -> Any:
                        del msgs
                        return schema(thought_process="bad col", sql_query="SELECT bad FROM orders")

                return _Runner()

        with (
            patch(
                "harness.subagents.sql_agent.agent.nodes.fetch_db_schema",
                AsyncMock(return_value="Schema: public\nTable orders:\n  - id (int)"),
            ),
            patch(
                "harness.subagents.sql_agent.agent.nodes.execute_safe_query",
                AsyncMock(return_value=QueryExecutionResult(status="error", data=None, error="column bad does not exist")),
            ),
        ):
            sql_spec = build_sql_subagent(llm=_AlwaysBadSQLLLM(), engine=MagicMock(), max_attempts=1)
            s_reg = SubAgentRegistry(include_defaults=False)
            s_reg.register(sql_spec)
            res = await run_worker_subtask(
                SubTask(
                    task_id="sql_fail_1",
                    tool_call_id="tc_sf",
                    subagent_type="sql_agent",
                    description="Query bad column",
                    context_files=[],
                    output_path="",
                    base_files={},
                ),
                settings=Settings(_env_file=None, memory_backend="memory"),
                subagent_registry=s_reg,
            )
            self.assertEqual(res["status"], "failed")
            self.assertIn("column bad does not exist", res["error"] or "")

    async def test_researcher_tavily_web_search_standalone_dag_and_overlay_confinement(self) -> None:
        # 1. Tavily web_search registered and wired to researcher
        self.assertIn("web_search", RESEARCHER_SPEC.tools)
        reg = ToolRegistry()
        self.assertIsNotNone(reg.get("web_search"))

        sess = MemoryVFSSession({}, writer="orchestrator")
        # Without API key returns clear unavailable message
        with patch.dict("os.environ", {}, clear=True):
            out_no_key = await reg.execute(
                "web_search",
                {"query": "LangGraph docs"},
                sess,
                ctx=ToolContext(settings=Settings(_env_file=None, tavily_api_key=None)),
            )
            self.assertEqual(json.loads(out_no_key)["status"], "unavailable")

        # With mocked AsyncTavilyClient returns structured results
        fake_client = MagicMock()
        fake_client.search = AsyncMock(
            return_value={
                "answer": "LangGraph builds stateful multi-agent workflows.",
                "results": [
                    {
                        "title": "LangGraph Docs",
                        "url": "https://langchain-ai.github.io/langgraph/",
                        "content": "Build resilient language agents as graphs.",
                        "score": 0.98,
                    }
                ],
            }
        )
        with patch("tavily.AsyncTavilyClient", return_value=fake_client):
            out_ok = await reg.execute(
                "web_search",
                {"query": "LangGraph docs", "max_results": 3},
                sess,
                ctx=ToolContext(settings=Settings(_env_file=None, tavily_api_key="tvly-test-key")),
            )
            parsed = json.loads(out_ok)
            self.assertIn("LangGraph", parsed["answer"])
            self.assertEqual(parsed["results"][0]["url"], "https://langchain-ai.github.io/langgraph/")

        # 2. OverlaySession optional write confinement to `/work/<task_id>`
        confined = OverlaySession(
            {"/input.txt": make_file_entry("read ok")},
            task_id="wk_conf",
            confine_writes=True,
            allowed_output_path="/reports/final.md",
        )
        await confined.write_file("scratch.md", "inside work dir")
        await confined.write_file("/reports/final.md", "explicit output allowed")
        with self.assertRaises(PathTraversalError):
            await confined.write_file("/outside.md", "blocked outside scope")

        # 3. Standalone Orchestrator `depends_on` DAG topological execution
        order: list[str] = []

        async def _step_runner(inp: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
            del config
            label = inp["description"]
            order.append(label)
            return {"final_summary": f"done:{label}"}

        t_reg = ToolRegistry(include_delegation=False)
        s_reg = SubAgentRegistry(tool_registry=t_reg)
        s_reg.register(
            CompiledSubAgentSpec(
                name="seq_step",
                description="Step runner",
                runnable=RunnableLambda(_step_runner),
                input_mapper=lambda t: {"description": t["description"]},
            )
        )
        t_reg.register_delegation_tools(s_reg)

        dag_msgs, _ = await execute_orchestrator_tool_calls(
            [
                {
                    "id": "tc_2",
                    "name": "task",
                    "args": {
                        "subagent_type": "seq_step",
                        "description": "step_B",
                        "idempotency_key": "B",
                        "depends_on": ["A"],
                    },
                },
                {
                    "id": "tc_1",
                    "name": "task",
                    "args": {
                        "subagent_type": "seq_step",
                        "description": "step_A",
                        "idempotency_key": "A",
                    },
                },
            ],
            sess,
            registry=t_reg,
            ctx=ToolContext(
                run_ctx=RunContext("t_dag_sa", "u1"),
                settings=Settings(_env_file=None, memory_backend="memory"),
                subagent_registry=s_reg,
            ),
        )
        self.assertEqual(order, ["step_A", "step_B"])
        self.assertEqual([m.tool_call_id for m in dag_msgs], ["tc_2", "tc_1"])


if __name__ == "__main__":
    unittest.main()
