"""Unit tests for Short-Term, User Long-Term, and Agent Memory system (offline mode)."""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from harness.core.config import RunContext
from harness.core.settings import Settings
from harness.core.spawner import (
    AsyncTaskManager,
    BaseStoreTaskStore,
    execute_orchestrator_tool_calls,
)
from harness.filesystem.backend import MemoryVFSSession
from harness.memory import MemoryPersistenceManager
from harness.subagents import SubAgentRegistry
from harness.tools import (
    ToolContext,
    ToolRegistry,
    get_orchestrator_memory_tools,
    get_worker_memory_tools,
)


class MockMemoryWorkerLLM(BaseChatModel):
    seen_system_prompts: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "mock-mem-worker"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "MockMemoryWorkerLLM":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen_system_prompts.append(str(messages[0].content))
        tool_msgs = [m for m in messages if m.type == "tool"]

        if len(tool_msgs) == 0:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "w_mem_1",
                                    "name": "save_memory",
                                    "args": {
                                        "content": "Always cite exact file paths in research reports.",
                                        "scope": "agent",
                                        "key": "citation_rule",
                                        "tags": ["research", "citations"],
                                        "importance": 4,
                                    },
                                },
                                {
                                    "id": "w_mem_illegal",
                                    "name": "save_memory",
                                    "args": {
                                        "content": "Attempt to overwrite user preferences from worker.",
                                        "scope": "user",
                                    },
                                },
                            ],
                        )
                    )
                ]
            )

        assert any("PermissionError" in str(m.content) for m in tool_msgs)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="Worker memory test finished."))]
        )


class TestMemorySystemOffline(unittest.IsolatedAsyncioTestCase):
    async def test_memory_lifecycle_scoping_dedup_consolidation_and_tools(self) -> None:
        self.assertEqual(len(get_orchestrator_memory_tools()), 5)
        self.assertEqual(len(get_worker_memory_tools()), 2)

        cfg = Settings(
            _env_file=None,
            memory_backend="memory",
            memory_embedding_model=None,
            memory_max_items_per_scope=5,
        )

        async with MemoryPersistenceManager(cfg, enable_vector_index=False) as pm:
            self.assertEqual(pm.backend_kind, "memory")
            mm = pm.create_memory_manager()

            alice_t1 = RunContext("thread_a1", "alice")
            alice_t2 = RunContext("thread_a2", "alice")
            bob_t1 = RunContext("thread_b1", "bob")

            # Noise rejection
            self.assertEqual((await mm.save(alice_t1, content="ok", scope="user")).action, "rejected_noise")
            self.assertEqual((await mm.save(alice_t1, content="thanks!", scope="user")).action, "rejected_noise")

            # Save + exact duplicate skip + key-based update
            r1 = await mm.save(
                alice_t1,
                content="Always respond concisely in Bengali with code examples.",
                scope="user",
                category="preference",
                key="comm_style",
                tags=["language", "style"],
                importance=5,
            )
            self.assertEqual(r1.action, "created")
            assert r1.record is not None

            r_dup = await mm.save(
                alice_t1,
                content="  always respond concisely in bengali with code examples. ",
                scope="user",
                category="preference",
            )
            self.assertEqual(r_dup.action, "skipped_duplicate")

            r_upd = await mm.save(
                alice_t2,
                content="Always respond concisely in Bengali with Python code examples.",
                scope="user",
                category="preference",
                key="comm_style",
                tags=["python"],
                importance=5,
            )
            self.assertEqual(r_upd.action, "updated")
            assert r_upd.record is not None
            self.assertEqual(r_upd.record.memory_id, r1.record.memory_id)
            self.assertIn("python", r_upd.record.tags)
            self.assertIn("style", r_upd.record.tags)

            # Cross-thread recall + strict user isolation
            alice_hits = await mm.recall(alice_t2, query="Bengali Python style", scopes=("user",))
            self.assertEqual(len(alice_hits), 1)
            self.assertEqual(alice_hits[0].record.key, "comm_style")
            self.assertEqual(await mm.recall(bob_t1, query="Bengali Python style", scopes=("user",)), [])

            # Removed scopes ('project', 'shared') must be rejected
            for bad_scope in ("project", "shared"):
                with self.assertRaises(ValueError):
                    await mm.save(alice_t1, content="Unsupported scope test", scope=bad_scope)  # type: ignore[arg-type]

            # Automatic cap enforcement on save() + consolidate() overflow pruning (limit=5)
            for i in range(7):
                await mm.save(
                    alice_t1,
                    content=f"Distinct user preference number {i} about database tooling variant_{i}.",
                    scope="user",
                    category="fact",
                    importance=1 if i < 3 else 4,
                )
            self.assertLessEqual(len(await mm.list_memories(alice_t1, scope="user")), 5)
            # Inject 2 unpruned legacy rows directly in BaseStore to verify consolidate() prunes overflow too
            for extra_i in range(2):
                await pm.store.aput(
                    alice_t1.user_memory_namespace,
                    f"mem_legacy_{extra_i}",
                    {
                        "memory_id": f"mem_legacy_{extra_i}",
                        "scope": "user",
                        "category": "fact",
                        "content": f"Legacy unpruned archive fact number {extra_i} xyz.",
                        "importance": 1,
                    },
                )
            report = await mm.consolidate(alice_t1, scope="user")
            self.assertEqual(report.after_count, 5)
            self.assertGreaterEqual(report.pruned_count, 2)

            # Context injection + worker permission enforcement via ToolRegistry
            t_reg = ToolRegistry(include_delegation=True)
            s_reg = SubAgentRegistry(tool_registry=t_reg)
            mock_llm = MockMemoryWorkerLLM()
            manager = AsyncTaskManager(
                settings=cfg,
                subagent_registry=s_reg,
                model_resolver=lambda _: mock_llm,
                checkpointer=pm.checkpointer,
                langgraph_store=pm.store,
                memory_manager=mm,
            )
            self.assertIsInstance(manager._store, BaseStoreTaskStore)

            sess = MemoryVFSSession({}, writer="orchestrator")
            ctx = ToolContext(
                run_ctx=alice_t2,
                state_files={},
                settings=cfg,
                subagent_registry=s_reg,
                task_manager=manager,
                memory_manager=mm,
                model_resolver=lambda _: mock_llm,
                agent_name="orchestrator",
            )

            msgs, _ = await execute_orchestrator_tool_calls(
                [
                    {"id": "m_rec", "name": "recall_memory", "args": {"query": "Bengali", "scopes": ["user"]}},
                    {"id": "t_res", "name": "task", "args": {"subagent_type": "researcher", "description": "Check style rules"}},
                ],
                sess,
                registry=t_reg,
                ctx=ctx,
            )
            self.assertGreaterEqual(json.loads(msgs[0].content)["count"], 1)
            self.assertIn("<persistent_memory>", mock_llm.seen_system_prompts[0])
            self.assertIn("Bengali", mock_llm.seen_system_prompts[0])

            # Agent memory isolation: researcher owns its memory; general-purpose cannot read researcher's scope
            res_mems = await mm.list_memories(alice_t2, scope="agent", actor_agent="researcher", agent_name="researcher")
            self.assertEqual(len(res_mems), 1)
            self.assertEqual(res_mems[0].key, "citation_rule")
            with self.assertRaises(PermissionError):
                await mm.list_memories(alice_t2, scope="agent", actor_agent="general-purpose", agent_name="researcher")

            # BaseStoreTaskStore recovers completed async task across fresh manager instances
            started = await manager.start(
                parent_thread_id="thread_a2",
                subagent_type="researcher",
                description="Async memory persistence check",
                run_ctx=alice_t2,
            )
            await asyncio.sleep(0.15)
            fresh_manager = AsyncTaskManager(
                settings=cfg,
                subagent_registry=s_reg,
                checkpointer=pm.checkpointer,
                langgraph_store=pm.store,
                memory_manager=mm,
            )
            recovered, _, _ = await fresh_manager.check(started["task_id"])
            self.assertEqual(recovered["status"], "success")

            # Orchestrator update_memory & delete_memory tools
            upd_msgs, _ = await execute_orchestrator_tool_calls(
                [
                    {"id": "m_upd", "name": "update_memory", "args": {"memory_id_or_key": "comm_style", "content": "Always respond in Bengali with concise Python examples.", "scope": "user"}},
                    {"id": "m_del", "name": "delete_memory", "args": {"memory_id_or_key": "comm_style", "scope": "user"}},
                ],
                sess,
                registry=t_reg,
                ctx=ctx,
            )
            self.assertEqual(json.loads(upd_msgs[0].content)["action"], "updated")
            self.assertEqual(json.loads(upd_msgs[1].content)["action"], "deleted")

            await manager.shutdown()
            await fresh_manager.shutdown()


if __name__ == "__main__":
    unittest.main()
