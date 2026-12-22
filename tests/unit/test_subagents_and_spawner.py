"""Unit tests for SubAgentRegistry, CompiledSubAgentSpec, sync parallel task, and AsyncTaskManager."""

from __future__ import annotations

import asyncio
import json
import time
import unittest
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from harness.core.config import RunContext
from harness.core.settings import Settings
from harness.core.spawner import (
    AsyncTaskManager,
    BaseStoreTaskStore,
    execute_orchestrator_tool_calls,
    make_ingest_async_node,
)
from harness.filesystem.backend import MemoryVFSSession
from harness.state import HarnessState, make_file_entry
from harness.subagents import (
    RESEARCHER_SPEC,
    CompiledSubAgentSpec,
    SubAgentRegistry,
    SubAgentSpec,
    get_subagent_registry,
)
from harness.subagents.registry import FORBIDDEN_WORKER_TOOLS as SUBAGENT_FORBIDDEN
from harness.subagents.researcher import RESEARCHER_PROMPT_PATH
from harness.tools import (
    FORBIDDEN_WORKER_TOOLS,
    ToolContext,
    ToolRegistry,
    build_start_async_task_tool,
    build_task_tool,
    get_async_subagent_tools,
    get_task_tools,
    start_async_task_tool,
    task_tool,
)


class AuditReport(BaseModel):
    severity: str
    findings: list[str]


@tool("count_lines")
def count_lines_tool(text: str) -> str:
    """Count lines in text."""
    return str(len(text.splitlines()))


class MockWorkerLLM(BaseChatModel):
    active_calls: int = 0
    max_observed_parallel: int = 0

    @property
    def _llm_type(self) -> str:
        return "mock-worker"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "MockWorkerLLM":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("Use async")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        sys_text = str(messages[0].content)
        human_texts = [str(m.content) for m in messages if m.type == "human"]
        tool_count = sum(1 for m in messages if m.type == "tool")

        if "PARALLEL_CHECK" in human_texts[0]:
            self.active_calls += 1
            self.max_observed_parallel = max(self.max_observed_parallel, self.active_calls)
            await asyncio.sleep(0.12)
            self.active_calls -= 1
            if "Required Output Schema" in sys_text and tool_count == 0:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {"id": "a1", "name": "count_lines", "args": {"text": "1\n2"}}
                                ],
                            )
                        )
                    ]
                )
            if "Required Output Schema" in sys_text:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content=json.dumps({"severity": "low", "findings": ["2 lines"]})
                            )
                        )
                    ]
                )
            if "Sub-agent type: `general-purpose`" in sys_text and tool_count == 0:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "gp1",
                                        "name": "write_file",
                                        "args": {"path": "/out_gp.txt", "content": "from gp"},
                                    }
                                ],
                            )
                        )
                    ]
                )
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="Parallel task done."))]
            )

        if "SLOW_ASYNC_TASK" in human_texts[0]:
            if tool_count == 0:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "s1",
                                        "name": "write_file",
                                        "args": {"path": "/partial.txt", "content": "step1"},
                                    }
                                ],
                            )
                        )
                    ]
                )
            if any("FOLLOW_UP_STEER" in ht for ht in human_texts):
                if tool_count == 1:
                    return ChatResult(
                        generations=[
                            ChatGeneration(
                                message=AIMessage(
                                    content="",
                                    tool_calls=[
                                        {
                                            "id": "s2",
                                            "name": "write_file",
                                            "args": {
                                                "path": "/steered.txt",
                                                "content": "steered_ok",
                                            },
                                        }
                                    ],
                                )
                            )
                        ]
                    )
                return ChatResult(
                    generations=[
                        ChatGeneration(message=AIMessage(content="Completed after steering!"))
                    ]
                )
            await asyncio.sleep(0.35)
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="Slow task finished."))]
            )

        if "CONFLICT_TASK" in human_texts[0]:
            if tool_count == 0:
                await asyncio.sleep(0.08)
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "cf1",
                                        "name": "write_file",
                                        "args": {"path": "/shared.txt", "content": "worker_version"},
                                    }
                                ],
                            )
                        )
                    ]
                )
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="Wrote /shared.txt"))]
            )

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Done"))])


class TestSubAgentsAndSpawner(unittest.IsolatedAsyncioTestCase):
    def test_default_registry_and_forbidden_tools(self) -> None:
        self.assertEqual(FORBIDDEN_WORKER_TOOLS, SUBAGENT_FORBIDDEN)
        reg = get_subagent_registry()
        self.assertEqual(reg.names(), ("general-purpose", "researcher", "sql_agent"))
        self.assertNotIn("coder", task_tool.description.lower())
        self.assertNotIn("coder", start_async_task_tool.description.lower())

        file_prompt = RESEARCHER_PROMPT_PATH.read_text(encoding="utf-8").strip()
        self.assertEqual(RESEARCHER_SPEC.system_prompt, file_prompt)

        self.assertIn("async_tasks", HarnessState.__annotations__)
        for removed in ("pending_batch", "worker_results", "batch_seq"):
            self.assertNotIn(removed, HarnessState.__annotations__)

        for forbidden in FORBIDDEN_WORKER_TOOLS:
            with self.assertRaises(PermissionError):
                SubAgentSpec(name="bad", description="bad", system_prompt="bad", tools=(forbidden,))

        self.assertEqual(len(get_task_tools(reg)), 1)
        self.assertEqual(len(get_async_subagent_tools(reg)), 5)

    async def test_parallel_sync_and_async_subagents(self) -> None:
        cfg = Settings(
            _env_file=None,
            memory_backend="memory",
            memory_embedding_model=None,
            max_parallel_subagents=3,
            max_concurrent_async_tasks=3,
            async_task_timeout_s=30.0,
        )
        t_reg = ToolRegistry(include_delegation=True)
        s_reg = SubAgentRegistry(tool_registry=t_reg)
        s_reg.register(
            {
                "name": "auditor",
                "description": "Structured auditor",
                "system_prompt": "Audit files.",
                "tools": ["read_file", count_lines_tool],
                "response_format": AuditReport,
            }
        )

        llm = MockWorkerLLM()
        lg_store = InMemoryStore()
        manager = AsyncTaskManager(
            settings=cfg,
            subagent_registry=s_reg,
            model_resolver=lambda _: llm,
            langgraph_store=lg_store,
        )
        self.assertIsInstance(manager._store, BaseStoreTaskStore)

        run_ctx = RunContext("thread_main", "user_1")
        sess = MemoryVFSSession({"/init.txt": make_file_entry("init")}, writer="orchestrator")
        ctx = ToolContext(
            run_ctx=run_ctx,
            state_files=await sess.snapshot(),
            settings=cfg,
            subagent_registry=s_reg,
            task_manager=manager,
            model_resolver=lambda _: llm,
        )

        # A. Mixed turn: write_file + 3 parallel sync task calls
        t0 = time.perf_counter()
        msgs, update = await execute_orchestrator_tool_calls(
            [
                {"id": "tc_w", "name": "write_file", "args": {"path": "/same_turn.txt", "content": "ok"}},
                {"id": "tc_1", "name": "task", "args": {"subagent_type": "general-purpose", "description": "PARALLEL_CHECK gp", "context_files": ["/same_turn.txt"]}},
                {"id": "tc_2", "name": "task", "args": {"subagent_type": "researcher", "description": "PARALLEL_CHECK researcher"}},
                {"id": "tc_3", "name": "task", "args": {"subagent_type": "auditor", "description": "PARALLEL_CHECK auditor"}},
            ],
            sess,
            registry=t_reg,
            ctx=ctx,
        )
        elapsed = time.perf_counter() - t0
        self.assertEqual([m.tool_call_id for m in msgs], ["tc_w", "tc_1", "tc_2", "tc_3"])
        self.assertGreaterEqual(llm.max_observed_parallel, 2)
        self.assertLess(elapsed, 0.45)
        self.assertIn("/same_turn.txt", update["files"])
        self.assertIn("/out_gp.txt", update["files"])
        self.assertEqual(json.loads(msgs[3].content), {"severity": "low", "findings": ["2 lines"]})

        # B. Async start -> check mid-flight -> update(interrupt) + cancel -> verify results
        sess_b = MemoryVFSSession({"/shared.txt": make_file_entry("v1")}, writer="orchestrator")
        ctx_b = ToolContext(
            run_ctx=run_ctx,
            state_files=await sess_b.snapshot(),
            settings=cfg,
            subagent_registry=s_reg,
            task_manager=manager,
            model_resolver=lambda _: llm,
        )
        msgs_b, upd_b = await execute_orchestrator_tool_calls(
            [
                {"id": "a1", "name": "start_async_task", "args": {"subagent_type": "general-purpose", "description": "SLOW_ASYNC_TASK 1"}},
                {"id": "a2", "name": "start_async_task", "args": {"subagent_type": "general-purpose", "description": "SLOW_ASYNC_TASK 2"}},
            ],
            sess_b,
            registry=t_reg,
            ctx=ctx_b,
        )
        t1_id = json.loads(msgs_b[0].content)["task_id"]
        t2_id = json.loads(msgs_b[1].content)["task_id"]
        self.assertIn(t1_id, upd_b["async_tasks"])
        await asyncio.sleep(0.08)

        list_msgs, _ = await execute_orchestrator_tool_calls(
            [{"id": "a_list", "name": "list_async_tasks", "args": {}}],
            sess_b,
            registry=t_reg,
            ctx=ctx_b,
        )
        self.assertEqual(len(json.loads(list_msgs[0].content)["tasks"]), 2)

        ctrl_msgs, _ = await execute_orchestrator_tool_calls(
            [
                {"id": "a_upd", "name": "update_async_task", "args": {"task_id": t1_id, "message": "FOLLOW_UP_STEER", "strategy": "interrupt"}},
                {"id": "a_can", "name": "cancel_async_task", "args": {"task_id": t2_id}},
            ],
            sess_b,
            registry=t_reg,
            ctx=ctx_b,
        )
        self.assertEqual(json.loads(ctrl_msgs[0].content)["status"], "running")
        self.assertEqual(json.loads(ctrl_msgs[1].content)["status"], "cancelled")
        self.assertIn("/partial.txt", json.loads(ctrl_msgs[1].content)["files_changed"])

        await asyncio.sleep(0.15)
        chk_final, upd_final = await execute_orchestrator_tool_calls(
            [{"id": "a_chk", "name": "check_async_task", "args": {"task_id": t1_id}}],
            sess_b,
            registry=t_reg,
            ctx=ctx_b,
        )
        final_data = json.loads(chk_final[0].content)
        self.assertEqual(final_data["status"], "success")
        self.assertEqual(final_data["result"], "Completed after steering!")
        self.assertIn("/steered.txt", upd_final["files"])

        # C. Enqueue strategy & VFS staleness conflict preservation on ingest
        rec_c = await manager.start(
            parent_thread_id="thread_conflict",
            subagent_type="general-purpose",
            description="CONFLICT_TASK",
            base_files={"/shared.txt": make_file_entry("v1")},
        )
        rec_q = await manager.start(
            parent_thread_id="thread_enqueue",
            subagent_type="general-purpose",
            description="SLOW_ASYNC_TASK enqueue",
            base_files={},
        )
        await asyncio.sleep(0.05)
        _, q_action = await manager.update(rec_q["task_id"], "FOLLOW_UP_STEER", strategy="enqueue")
        self.assertEqual(q_action, "queued")

        await asyncio.sleep(0.18)
        parent_files = {"/shared.txt": make_file_entry("parent_newer_edit", writer="orchestrator")}
        ingest = make_ingest_async_node(task_manager=manager)
        ingested = await ingest(
            {"files": parent_files},
            config={"configurable": {"thread_id": "thread_conflict", "user_id": "u"}},
        )
        self.assertEqual(len(ingested["messages"]), 1)
        self.assertIn("Conflicts:", ingested["messages"][0].content)
        self.assertNotIn("/shared.txt", ingested.get("files", {}))
        self.assertIn(f"/work/{rec_c['task_id']}/conflicts/shared.txt", ingested["files"])
        self.assertEqual(
            await ingest({"files": parent_files}, config={"configurable": {"thread_id": "thread_conflict"}}),
            {},
        )

        await asyncio.sleep(0.55)
        rec_q_done, _, _ = await manager.check(rec_q["task_id"])
        self.assertEqual(rec_q_done["status"], "success")
        self.assertIn("/steered.txt", rec_q_done["files_changed"])

        await manager.shutdown()

    async def test_compiled_subagent_sync_and_async(self) -> None:
        class CustomMessagesState(TypedDict):
            messages: Annotated[list[AnyMessage], add_messages]
            delta: dict[str, Any]
            notes: str

        async def step_1(state: CustomMessagesState) -> dict[str, Any]:
            return {"notes": f"analyzed:{state['messages'][-1].content}"}

        async def step_2(state: CustomMessagesState) -> dict[str, Any]:
            return {
                "messages": [AIMessage(content=f"Result({state['notes']}, turns={len(state['messages'])})")],
                "delta": {"/compiled_out.txt": make_file_entry(state["notes"], writer="msg_graph")},
            }

        builder = StateGraph(CustomMessagesState)
        builder.add_node("analyze", step_1)
        builder.add_node("respond", step_2)
        builder.add_edge(START, "analyze")
        builder.add_edge("analyze", "respond")
        builder.add_edge("respond", END)
        compiled = builder.compile(checkpointer=MemorySaver())

        t_reg = ToolRegistry(include_delegation=True)
        s_reg = SubAgentRegistry(tool_registry=t_reg)
        s_reg.register(
            CompiledSubAgentSpec(
                name="custom-msg",
                description="Messages-based compiled workflow",
                runnable=compiled,
            )
        )
        self.assertIn("(compiled workflow)", build_task_tool(s_reg).description)
        self.assertIn("custom-msg", build_start_async_task_tool(s_reg).description)

        cfg = Settings(_env_file=None, memory_backend="memory", memory_embedding_model=None)
        manager = AsyncTaskManager(settings=cfg, subagent_registry=s_reg)
        sess = MemoryVFSSession({}, writer="orchestrator")
        ctx = ToolContext(
            run_ctx=RunContext("thread_comp", "u1"),
            state_files={},
            settings=cfg,
            subagent_registry=s_reg,
            task_manager=manager,
        )

        msgs, upd = await execute_orchestrator_tool_calls(
            [{"id": "c1", "name": "task", "args": {"subagent_type": "custom-msg", "description": "Hello"}}],
            sess,
            registry=t_reg,
            ctx=ctx,
        )
        self.assertIn("Result(analyzed:Hello, turns=1)", msgs[0].content)
        self.assertIn("/compiled_out.txt", upd["files"])

        start_rec = await manager.start(
            parent_thread_id="thread_comp",
            subagent_type="custom-msg",
            description="Initial",
        )
        await asyncio.sleep(0.08)
        await manager.update(start_rec["task_id"], "Follow-up")
        await asyncio.sleep(0.08)
        done, _, _ = await manager.check(start_rec["task_id"])
        self.assertEqual(done["status"], "success")
        self.assertIn("turns=3", done["result_summary"] or "")

        await manager.shutdown()


if __name__ == "__main__":
    unittest.main()
