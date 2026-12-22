"""Live integration test for PostgreSQL (Supabase) + OpenAI semantic memory persistence.

Run explicitly with:
    RUN_LIVE_DB_TESTS=1 .venv/bin/python -m unittest discover -s tests/integration -v
"""

from __future__ import annotations

import os
import unittest
import uuid
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from harness.core.config import RunContext
from harness.core.settings import Settings
from harness.core.spawner import BaseStoreTaskStore
from harness.memory import MemoryContextBuilder, MemoryPersistenceManager


class _EchoState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def _echo_node(state: _EchoState) -> dict[str, list[AnyMessage]]:
    return {"messages": [AIMessage(content=f"echo:{state['messages'][-1].content}")]}


@unittest.skipUnless(
    os.getenv("RUN_LIVE_DB_TESTS") == "1",
    "Set RUN_LIVE_DB_TESTS=1 to run live PostgreSQL + OpenAI restart persistence tests.",
)
class TestLivePostgresMemoryPersistence(unittest.IsolatedAsyncioTestCase):
    async def test_short_term_long_term_and_taskstore_survive_restart(self) -> None:
        settings = Settings()
        self.assertIsNotNone(settings.supabase_db_uri)
        self.assertEqual(settings.memory_embedding_model, "openai:text-embedding-3-small")

        test_uid = f"verify_user_{uuid.uuid4().hex[:8]}"
        test_agent = f"verify_agent_{uuid.uuid4().hex[:8]}"
        test_tid = f"verify_thread_{uuid.uuid4().hex[:8]}"
        rctx_1 = RunContext(test_tid, test_uid)
        rctx_2 = RunContext(f"{test_tid}_2", test_uid)

        # Session 1: write memories, thread checkpoint, and BaseStoreTaskStore entry
        async with MemoryPersistenceManager(settings) as pm1:
            self.assertEqual(pm1.backend_kind, "postgres")
            self.assertTrue(pm1.vector_enabled)
            mm1 = pm1.create_memory_manager()

            u_res = await mm1.save(
                rctx_1,
                content="Always reply in concise Bengali with typed Python code snippets.",
                scope="user",
                category="preference",
                key="reply_style",
                tags=["bengali", "python"],
                importance=5,
            )
            assert u_res.record is not None
            saved_user_id = u_res.record.memory_id

            a_res = await mm1.save(
                rctx_1,
                content="Use prepare_threshold=None on Supabase port 6543 to avoid duplicate prepared statement errors.",
                scope="agent",
                category="agent_knowledge",
                key="supabase_pooler_rule",
                tags=["postgres", "supabase"],
                importance=4,
                actor_agent="orchestrator",
                agent_name=test_agent,
            )
            assert a_res.record is not None
            saved_agent_id = a_res.record.memory_id

            b1 = StateGraph(_EchoState)
            b1.add_node("echo", _echo_node)
            b1.add_edge(START, "echo")
            b1.add_edge("echo", END)
            g1 = b1.compile(checkpointer=pm1.checkpointer)
            out1 = await g1.ainvoke(
                {"messages": [HumanMessage(content="remember this thread")]},
                config={"configurable": {"thread_id": test_tid}},
            )
            self.assertEqual(out1["messages"][-1].content, "echo:remember this thread")

            tstore1 = BaseStoreTaskStore(pm1.store)
            persisted_task_id = f"atask_{uuid.uuid4().hex[:8]}"
            await tstore1.put(
                test_tid,
                {
                    "task_id": persisted_task_id,
                    "subagent_type": "researcher",
                    "description": "Persist across restart",
                    "status": "success",
                    "steps": 2,
                    "last_action": "completed",
                    "created_at": u_res.record.created_at,
                    "last_checked_at": None,
                    "last_updated_at": u_res.record.updated_at,
                    "base_versions": {},
                    "result_summary": "Persisted ok",
                    "structured": None,
                    "error": None,
                    "files_changed": [],
                    "delivered": False,
                },
            )

        # Session 2: fresh MemoryPersistenceManager simulating full application restart
        async with MemoryPersistenceManager(settings) as pm2:
            self.assertEqual(pm2.backend_kind, "postgres")
            self.assertTrue(pm2.vector_enabled)
            mm2 = pm2.create_memory_manager()

            try:
                sem_hits = await mm2.recall(
                    rctx_2,
                    query="How does the human want answers formatted?",
                    scopes=("user",),
                    limit=3,
                )
                self.assertGreaterEqual(len(sem_hits), 1)
                self.assertEqual(sem_hits[0].record.memory_id, saved_user_id)

                agent_hits = await mm2.recall(
                    rctx_2,
                    query="transaction pooler prepared statement bug",
                    scopes=("agent",),
                    actor_agent="orchestrator",
                    agent_name=test_agent,
                    limit=3,
                )
                self.assertGreaterEqual(len(agent_hits), 1)
                self.assertEqual(agent_hits[0].record.memory_id, saved_agent_id)

                ctx_block = await MemoryContextBuilder(mm2).build_prompt_block(
                    rctx_2,
                    query="Write a database helper",
                    agent_name=test_agent,
                )
                self.assertIn("<persistent_memory>", ctx_block)
                self.assertIn("concise Bengali", ctx_block)
                self.assertIn("prepare_threshold=None", ctx_block)

                b2 = StateGraph(_EchoState)
                b2.add_node("echo", _echo_node)
                b2.add_edge(START, "echo")
                b2.add_edge("echo", END)
                g2 = b2.compile(checkpointer=pm2.checkpointer)
                snap = await g2.aget_state({"configurable": {"thread_id": test_tid}})
                self.assertEqual(len(snap.values["messages"]), 2)
                self.assertEqual(snap.values["messages"][-1].content, "echo:remember this thread")

                tstore2 = BaseStoreTaskStore(pm2.store)
                recovered = await tstore2.get(persisted_task_id)
                self.assertIsNotNone(recovered)
                assert recovered is not None
                self.assertEqual(recovered.record["result_summary"], "Persisted ok")
            finally:
                await mm2.delete(rctx_2, memory_id_or_key=saved_user_id, scope="user")
                await mm2.delete(rctx_2, memory_id_or_key=saved_agent_id, scope="agent", agent_name=test_agent)
                await pm2.store.adelete(("async_tasks", test_tid), persisted_task_id)
                await pm2.store.adelete(("async_tasks_index",), persisted_task_id)
                await pm2.checkpointer.adelete_thread(test_tid)


if __name__ == "__main__":
    unittest.main()
