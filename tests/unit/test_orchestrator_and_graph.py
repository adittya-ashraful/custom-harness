"""End-to-end unit tests for prompts/system.md, build_harness_graph(), and OrchestratorAgent."""

from __future__ import annotations

import unittest
from typing import Any

from fastmcp import FastMCP
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from mcp.types import ToolAnnotations

from harness.core.settings import BackendMismatchError, Settings
from harness.graph import SYSTEM_PROMPT_PATH, build_harness_graph, load_system_prompt
from harness.mcp.config import MCPServerConfig
from harness.orchestrator import OrchestratorAgent


class _RecordingScriptedModel(BaseChatModel):
    """Fake chat model that records system prompts & bound tool names while replaying responses."""

    responses: list[AIMessage]
    cursor: list[int]
    seen_system_prompts: list[str]
    seen_tool_sets: list[list[str]]
    bound_tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "recording_scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _RecordingScriptedModel:
        del kwargs
        names = [getattr(t, "name", str(t)) for t in tools]
        return _RecordingScriptedModel.model_construct(
            responses=self.responses,
            cursor=self.cursor,
            seen_system_prompts=self.seen_system_prompts,
            seen_tool_sets=self.seen_tool_sets,
            bound_tool_names=names,
        )

    def _generate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        sys_parts = [str(msg.content) for msg in messages if isinstance(msg, SystemMessage)]
        if sys_parts:
            self.seen_system_prompts.append("\n\n".join(sys_parts))
        self.seen_tool_sets.append(list(self.bound_tool_names))
        idx = self.cursor[0]
        if idx < len(self.responses):
            msg = self.responses[idx]
            self.cursor[0] = idx + 1
        else:
            msg = AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _make_scripted(responses: list[AIMessage]) -> _RecordingScriptedModel:
    return _RecordingScriptedModel.model_construct(
        responses=list(responses),
        cursor=[0],
        seen_system_prompts=[],
        seen_tool_sets=[],
        bound_tool_names=[],
    )


def _build_ops_mcp_server() -> FastMCP:
    srv = FastMCP("ops_demo")

    @srv.tool(annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True))
    def lookup(item_id: str) -> str:
        """Look up status of an item."""
        return f"status:{item_id}=active"

    @srv.tool(annotations=ToolAnnotations(destructiveHint=True))
    def purge_data(dataset: str) -> str:
        """Destructively purge a dataset."""
        return f"purged:{dataset}"

    return srv


class TestOrchestratorAndGraph(unittest.IsolatedAsyncioTestCase):
    def test_system_prompt_loading_and_subagent_catalog_rendering(self) -> None:
        self.assertTrue(SYSTEM_PROMPT_PATH.is_file())
        rendered = load_system_prompt()
        self.assertNotIn("{{subagent_catalog}}", rendered)
        self.assertIn("general-purpose", rendered)
        self.assertIn("researcher", rendered)
        self.assertIn("sql_agent", rendered)
        # Ensure removed/unrequested concepts are absent
        self.assertNotIn("project_id", rendered)
        self.assertNotIn("/offloaded/", rendered)
        self.assertNotIn("`coder`", rendered)

    async def test_orchestrator_e2e_planning_vfs_memory_subagent_and_mcp(self) -> None:
        orch_llm = _make_scripted(
            [
                # Turn 1, Step 1: plan + write file + save user memory + MCP read + sync sub-agent
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "tc_todo",
                            "name": "write_todos",
                            "args": {
                                "content": "- [x] Plan work\n- [~] Gather findings\n- [ ] Finalize report"
                            },
                        },
                        {
                            "id": "tc_file",
                            "name": "write_file",
                            "args": {"path": "/notes.md", "content": "Initial architecture notes"},
                        },
                        {
                            "id": "tc_mem",
                            "name": "save_memory",
                            "args": {
                                "content": "User prefers concise Bengali summaries.",
                                "scope": "user",
                                "category": "preference",
                            },
                        },
                        {
                            "id": "tc_mcp",
                            "name": "ops_lookup",
                            "args": {"item_id": "srv-42"},
                        },
                        {
                            "id": "tc_sub",
                            "name": "task",
                            "args": {
                                "subagent_type": "researcher",
                                "description": "Inspect /notes.md and summarize.",
                                "context_files": ["/notes.md"],
                                "output_path": "/work/summary.md",
                            },
                        },
                    ],
                ),
                # Turn 1, Step 2: finish with final answer
                AIMessage(content="All tasks completed: srv-42 is active and summary saved."),
                # Turn 2 on a fresh thread for the same user (tests cross-thread persistent memory)
                AIMessage(content="Remembered your Bengali preference on this new thread."),
            ]
        )

        worker_llm = _make_scripted(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "w_write",
                            "name": "write_file",
                            "args": {
                                "path": "/work/summary.md",
                                "content": "Researcher verified /notes.md.",
                            },
                        }
                    ],
                ),
                AIMessage(content="Verified /notes.md and wrote /work/summary.md."),
            ]
        )

        def resolver(model_id: str) -> BaseChatModel:
            if model_id == settings.orchestrator_model:
                return orch_llm
            return worker_llm

        settings = Settings(
            memory_backend="memory",
            memory_embedding_model=None,
            mcp_health_check_interval_s=0.0,
        )
        ops_cfg = MCPServerConfig(
            name="ops",
            transport="in_memory",
            in_memory_server=_build_ops_mcp_server(),
        )

        async with OrchestratorAgent(
            settings=settings,
            model_resolver=resolver,
            checkpointer=MemorySaver(),
            store=InMemoryStore(),
            initial_mcp_servers=[ops_cfg],
            enable_persistence=False,
            enable_mcp=True,
            start_health_monitor=False,
        ) as agent:
            res1 = await agent.ainvoke(
                "Run full workflow and remember my preference.",
                thread_id="thread_e2e_1",
                user_id="ashraful",
            )
            self.assertFalse(res1.interrupted)
            self.assertIn("srv-42 is active", res1.response)
            self.assertIn("/notes.md", res1.live_files)
            self.assertIn("/work/summary.md", res1.live_files)

            todos = await agent.get_todos(thread_id="thread_e2e_1", user_id="ashraful")
            self.assertEqual(todos["counts"]["total"], 3)
            self.assertEqual(todos["counts"]["completed"], 1)
            self.assertEqual(todos["counts"]["in_progress"], 1)

            # Second LLM call in Turn 1 saw dynamic <active_plan>, <mcp_servers>, and <persistent_memory>
            self.assertGreaterEqual(len(orch_llm.seen_system_prompts), 2)
            second_prompt = orch_llm.seen_system_prompts[1]
            self.assertIn("<active_plan>", second_prompt)
            self.assertIn("<mcp_servers>", second_prompt)
            self.assertIn("ops", second_prompt)
            self.assertIn("<persistent_memory>", second_prompt)
            self.assertIn("User prefers concise Bengali summaries.", second_prompt)

            # Unified toolset bound both native & MCP tools
            bound = set(orch_llm.seen_tool_sets[0])
            self.assertIn("write_todos", bound)
            self.assertIn("task", bound)
            self.assertIn("save_memory", bound)
            self.assertIn("ops_lookup", bound)

            # Cross-thread persistence: new thread_id for same user_id gets user long-term memory
            res2 = await agent.ainvoke(
                "Hello again on a brand new thread!",
                thread_id="thread_e2e_2",
                user_id="ashraful",
            )
            self.assertIn("Bengali preference", res2.response)
            third_prompt = orch_llm.seen_system_prompts[2]
            self.assertIn("User prefers concise Bengali summaries.", third_prompt)

    async def test_rolling_summarization_compacts_history(self) -> None:
        orch_llm = _make_scripted(
            [
                AIMessage(content="A" * 200),
                AIMessage(content="B" * 200),
                AIMessage(content="C" * 200),
                AIMessage(content="Final concise answer using summary."),
            ]
        )
        sum_llm = _make_scripted(
            [
                AIMessage(content="Condensed turn 1."),
                AIMessage(content="Condensed earlier turns A and B."),
            ]
        )

        settings = Settings(
            memory_backend="memory",
            memory_embedding_model=None,
            summary_trigger_tokens=50,
            summary_keep_messages=2,
            mcp_health_check_interval_s=0.0,
        )

        async with OrchestratorAgent(
            settings=settings,
            model_resolver=orch_llm,
            summary_model=sum_llm,
            checkpointer=MemorySaver(),
            store=InMemoryStore(),
            enable_persistence=False,
            enable_mcp=False,
        ) as agent:
            await agent.ainvoke("Turn 1 " + ("x" * 120), thread_id="thread_sum", user_id="u1")
            await agent.ainvoke("Turn 2 " + ("y" * 120), thread_id="thread_sum", user_id="u1")
            res3 = await agent.ainvoke("Turn 3 " + ("z" * 120), thread_id="thread_sum", user_id="u1")
            self.assertEqual(res3.summary, "Condensed turn 1.")
            res4 = await agent.ainvoke("Turn 4 short question", thread_id="thread_sum", user_id="u1")

            self.assertEqual(res4.summary, "Condensed earlier turns A and B.")
            self.assertIn("<conversation_summary>", orch_llm.seen_system_prompts[-1])
            self.assertIn("Condensed earlier turns A and B.", orch_llm.seen_system_prompts[-1])

    async def test_hitl_interrupt_and_aresume_and_astream(self) -> None:
        orch_llm = _make_scripted(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "tc_purge",
                            "name": "ops_purge_data",
                            "args": {"dataset": "temp_cache"},
                        }
                    ],
                ),
                AIMessage(content="Dataset temp_cache has been purged after approval."),
                AIMessage(content="Streaming check ok."),
            ]
        )
        settings = Settings(
            memory_backend="memory",
            memory_embedding_model=None,
            mcp_hitl_default_mode="destructive",
            mcp_health_check_interval_s=0.0,
        )
        ops_cfg = MCPServerConfig(
            name="ops",
            transport="in_memory",
            in_memory_server=_build_ops_mcp_server(),
        )

        async with OrchestratorAgent(
            settings=settings,
            model_resolver=orch_llm,
            checkpointer=MemorySaver(),
            store=InMemoryStore(),
            initial_mcp_servers=[ops_cfg],
            enable_persistence=False,
            enable_mcp=True,
            start_health_monitor=False,
        ) as agent:
            paused = await agent.ainvoke(
                "Please purge temp_cache.",
                thread_id="thread_hitl",
                user_id="ashraful",
            )
            self.assertTrue(paused.interrupted)
            self.assertEqual(len(paused.interrupts), 1)
            self.assertEqual(paused.interrupts[0]["type"], "mcp_tool_approval")
            self.assertEqual(paused.interrupts[0]["tool"], "ops_purge_data")

            resumed = await agent.aresume(
                {"action": "approve", "reviewer": "ashraful"},
                thread_id="thread_hitl",
                user_id="ashraful",
            )
            self.assertFalse(resumed.interrupted)
            self.assertIn("purged after approval", resumed.response)

            chunks = [
                c
                async for c in agent.astream(
                    "Stream test",
                    thread_id="thread_hitl",
                    user_id="ashraful",
                )
            ]
            self.assertTrue(len(chunks) > 0)

    async def test_vfs_backend_mismatch_guard(self) -> None:
        settings = Settings(
            memory_backend="memory",
            memory_embedding_model=None,
            mcp_health_check_interval_s=0.0,
        )
        llm = _make_scripted([AIMessage(content="should not run")])
        graph = build_harness_graph(
            settings=settings,
            model_resolver=llm,
            checkpointer=MemorySaver(),
        )
        with self.assertRaises(BackendMismatchError):
            await graph.ainvoke(
                {"messages": [], "vfs_backend": "disk"},  # type: ignore[typeddict-item]
                config={"configurable": {"thread_id": "t_bad_vfs", "user_id": "u1"}},
            )


if __name__ == "__main__":
    unittest.main()
