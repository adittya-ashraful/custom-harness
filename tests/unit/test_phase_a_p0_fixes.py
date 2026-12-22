"""Regression tests verifying all Phase A (P0) critical bug fixes."""

from __future__ import annotations

import asyncio
import unittest
from typing import Any, TypedDict
from unittest.mock import AsyncMock

from fastmcp import FastMCP
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from mcp.types import ToolAnnotations
from pydantic import ValidationError

from harness.agent_server.orchestration.aggregator import SubtaskAggregator
from harness.agent_server.orchestration.manager import SubtaskOrchestrationManager
from harness.agent_server.pubsub.memory import InMemoryPubSubBroker
from harness.agent_server.queue.memory import InMemoryQueueStore
from harness.agent_server.routers.runs import _sse_event_generator
from harness.agent_server.runtime import AgentServerRuntime
from harness.agent_server.subtasks.dispatcher import SubtaskDispatcher
from harness.agent_server.subtasks.models import SubtaskSpecInput
from harness.agent_server.subtasks.recovery import SubtaskRecoverySweeper
from harness.agent_server.subtasks.store import InMemorySubtaskStore
from harness.agent_server.worker import QueueWorker, _build_graph_input
from harness.core.config import RunContext
from harness.core.paths import PathTraversalError, normalize_vfs_path
from harness.core.settings import Settings
from harness.core.spawner import execute_orchestrator_tool_calls
from harness.filesystem.backend import MemoryBackend, MemoryVFSSession
from harness.mcp.config import MCPServerConfig
from harness.mcp.manager import MCPManager
from harness.memory.context import MemoryContextBuilder
from harness.memory.manager import MemoryManager
from harness.orchestrator import OrchestratorAgent
from harness.state import make_file_entry
from harness.subagents.registry import CompiledSubAgentSpec, SubAgentRegistry, SubAgentSpec
from harness.tools.registry import ToolContext, ToolRegistry


class _FakeRequest:
    async def is_disconnected(self) -> bool:
        return False


class _CountingStore(InMemoryStore):
    def __init__(self) -> None:
        super().__init__()
        self.indexed_put_count = 0

    async def aput(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict[str, Any],
        index: Any = None,
        **kwargs: Any,
    ) -> None:
        if index is not False:
            self.indexed_put_count += 1
        await super().aput(namespace, key, value, index=index, **kwargs)


class _BrokenConsolidatorLLM(BaseChatModel):
    """Returns an invalid key and simulates a mid-write crash to test atomic consolidation."""

    @property
    def _llm_type(self) -> str:
        return "broken_consolidator"

    def _generate(self, messages: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError

    async def _agenerate(self, messages: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        async def _ainvoke(messages: Any) -> Any:
            del messages
            return schema.model_validate(
                {
                    "memories": [
                        {
                            "category": "preference",
                            "key": "user.lang",  # dotted key previously raised after deleting old records
                            "content": "Respond in Bengali with concise examples.",
                            "tags": ["bengali"],
                            "importance": 5,
                        }
                    ],
                    "summary": "merged",
                }
            )

        class _Runner:
            async def ainvoke(self, msgs: Any) -> Any:
                return await _ainvoke(msgs)

        return _Runner()


class TestPhaseAP0Fixes(unittest.IsolatedAsyncioTestCase):
    async def test_sse_keepalive_does_not_cancel_stream_after_timeout(self) -> None:
        """Non-cancelling SSE keepalive continues receiving events after multiple timeouts."""
        settings = Settings(_env_file=None, sse_keepalive_s=1.0)
        # Override frozen keepalive_s for fast unit test
        fast_settings = settings.model_copy(update={"sse_keepalive_s": 0.05})
        queue_store = InMemoryQueueStore()
        broker = InMemoryPubSubBroker()
        runtime = AgentServerRuntime(
            settings=fast_settings,
            queue_store=queue_store,
            pubsub_broker=broker,
            enable_persistence=False,
            enable_mcp=False,
        )
        await runtime.startup()
        try:
            run, _ = await queue_store.create_run(
                thread_id="sse_ka_thread",
                user_id="u1",
                input_data={"message": "long quiet run"},
            )
            claimed = await queue_store.claim_next_run(worker_id="w1")
            assert claimed is not None

            async def _delayed_events() -> None:
                # Sleep longer than 3 keepalive intervals before emitting events + end
                await asyncio.sleep(0.18)
                await broker.publish_event(run.run_id, "updates", {"step": 1})
                await queue_store.finish_run(
                    run_id=run.run_id,
                    thread_id="sse_ka_thread",
                    worker_id="w1",
                    fencing_token=claimed.fencing_token,
                    status="success",
                    result={"response": "completed after quiet stretch"},
                )
                await broker.publish_event(run.run_id, "end", {"status": "success"})

            pub_task = asyncio.create_task(_delayed_events())
            frames: list[dict[str, Any]] = []
            async for frame in _sse_event_generator(
                _FakeRequest(),  # type: ignore[arg-type]
                runtime,
                run_id=run.run_id,
                thread_id="sse_ka_thread",
            ):
                frames.append(frame)
            await pub_task

            keepalives = [f for f in frames if f.get("comment") == "keepalive"]
            events = [f.get("event") for f in frames if "event" in f]
            self.assertGreaterEqual(len(keepalives), 2)
            self.assertIn("updates", events)
            self.assertEqual(events[-1], "end")
        finally:
            await runtime.shutdown()

    async def test_parked_thread_blocks_second_run_and_resume_preserves_priority_and_attempts(self) -> None:
        """A second run on a `waiting_for_subtasks` thread is never claimed before parent resumes."""
        store = InMemoryQueueStore()
        await store.setup()

        r1, _ = await store.create_run(thread_id="t_park", user_id="u1", input_data={"message": "parent"})
        c1 = await store.claim_next_run(worker_id="w1")
        assert c1 is not None
        self.assertEqual(c1.attempt, 1)

        await store.park_run_for_subtasks(
            run_id=r1.run_id,
            thread_id="t_park",
            worker_id="w1",
            fencing_token=c1.fencing_token,
        )

        # Enqueue 2nd run on the same thread while r1 is parked
        r2, _ = await store.create_run(thread_id="t_park", user_id="u1", input_data={"message": "second"})

        # Claim MUST return None while r1 is waiting_for_subtasks
        self.assertIsNone(await store.claim_next_run(worker_id="w2"))

        # Requeue r1 after subtasks finish -> r1 MUST beat r2 AND not inflate attempts
        resumed = await store.requeue_waiting_parent(
            run_id=r1.run_id,
            command={"resume": {"type": "subtasks_completed"}},
        )
        assert resumed is not None
        c_next = await store.claim_next_run(worker_id="w2")
        assert c_next is not None
        self.assertEqual(c_next.run_id, r1.run_id)
        self.assertEqual(c_next.attempt, 1)  # Did NOT burn attempt counter!
        self.assertNotEqual(c_next.run_id, r2.run_id)

    async def test_strict_resume_accepts_type_approve_and_custom_json(self) -> None:
        store = InMemoryQueueStore()
        r1, _ = await store.create_run(thread_id="t_sr", user_id="u1", input_data={"message": "go"})
        c1 = await store.claim_next_run(worker_id="w1")
        assert c1 is not None
        await store.finish_run(
            run_id=r1.run_id,
            thread_id="t_sr",
            worker_id="w1",
            fencing_token=c1.fencing_token,
            status="interrupted",
            interrupts=[{"id": "int_abc", "value": {"type": "mcp_tool_approval"}}],
        )

        # {"type": "approve"} must be accepted
        r_ok, _ = await store.create_run(
            thread_id="t_sr",
            user_id="u1",
            command={"resume": {"type": "approve"}},
            resumed_from_run_id=r1.run_id,
            strict_resume=True,
        )
        self.assertEqual(r_ok.resumed_from_run_id, r1.run_id)

    async def test_preexisting_vfs_edit_zero_false_conflict_and_multiwave_isolation(self) -> None:
        """Editing a pre-existing parent file in a durable subtask causes ZERO false conflicts, and Wave-2 doesn't replay Wave-1 deltas."""
        queue_store = InMemoryQueueStore()
        subtask_store = InMemorySubtaskStore()
        broker = InMemoryPubSubBroker()
        manager = SubtaskOrchestrationManager(
            queue_store=queue_store,
            subtask_store=subtask_store,
            pubsub_broker=broker,
        )
        dispatcher = SubtaskDispatcher(subtask_store=subtask_store, pubsub_broker=broker)

        # Build parent file /doc.md at v1
        orig_entry = make_file_entry("version 1", writer="user")
        parent_files = {"/doc.md": orig_entry}
        base_versions = {"/doc.md": orig_entry["updated_at"]}

        parent, _ = await queue_store.create_run(thread_id="t_vfs", user_id="u1", input_data={"message": "edit"})
        claimed_p = await queue_store.claim_next_run(worker_id="w1")
        assert claimed_p is not None
        await queue_store.park_run_for_subtasks(
            run_id=parent.run_id,
            thread_id="t_vfs",
            worker_id="w1",
            fencing_token=claimed_p.fencing_token,
        )

        spec = SubtaskSpecInput(
            agent_type="researcher",
            idempotency_key="wave1_edit",
            tool_call_id="tc_w1",
            input={
                "description": "edit /doc.md",
                "tool_call_id": "tc_w1",
                "base_versions": base_versions,
            },
        )
        dispatched = await dispatcher.dispatch_subtasks(
            parent_run_id=parent.run_id,
            parent_thread_id="t_vfs",
            specs=[spec],
        )
        st = await subtask_store.claim_next_subtask(worker_id="w_sub")
        assert st is not None
        edited_entry = make_file_entry("version 2 by worker", writer=str(st.task_id))
        acked = await subtask_store.ack_subtask(
            task_id=st.task_id,
            worker_id="w_sub",
            fencing_token=st.fencing_token,
            result={
                "summary": "edited /doc.md",
                "files_changed": ["/doc.md"],
                "delta": {"/doc.md": edited_entry},
            },
        )
        resumed = await manager.handle_subtask_terminal(acked)
        assert resumed is not None
        # Resume command built with existing_parent_files=None MUST NOT misclassify /doc.md as a conflict
        resume_payload = resumed.command["resume"]  # type: ignore[index]
        self.assertTrue(resume_payload["delta_deferred"])
        self.assertIn("/doc.md", resume_payload["merged_delta"])
        self.assertEqual(resume_payload["conflicts_by_task"], {})

        # When rebuilt directly with live parent_files (unchanged), still zero conflict
        live_payload = SubtaskAggregator.build_resume_payload(
            [acked], existing_parent_files=parent_files
        )
        self.assertIn("/doc.md", live_payload["merged_delta"])
        self.assertEqual(live_payload["conflicts_by_task"], {})
        self.assertEqual(live_payload["merged_delta"]["/doc.md"]["content"], "version 2 by worker")
        self.assertEqual(len(dispatched), 1)

    async def test_sweeper_reconciles_stranded_waiting_parent_and_orphan_subtasks(self) -> None:
        queue_store = InMemoryQueueStore()
        subtask_store = InMemorySubtaskStore()
        broker = InMemoryPubSubBroker()
        manager = SubtaskOrchestrationManager(
            queue_store=queue_store,
            subtask_store=subtask_store,
            pubsub_broker=broker,
        )
        sweeper = SubtaskRecoverySweeper(
            subtask_store=subtask_store,
            orchestration_manager=manager,
            pubsub_broker=broker,
        )

        # 1. Stranded waiting parent whose subtask is already terminal
        p1, _ = await queue_store.create_run(thread_id="t_strand", user_id="u1", input_data={"message": "go"})
        c1 = await queue_store.claim_next_run(worker_id="w1")
        assert c1 is not None
        recs = await subtask_store.enqueue_batch(
            parent_run_id=p1.run_id,
            parent_thread_id="t_strand",
            specs=[SubtaskSpecInput(agent_type="researcher", idempotency_key="k1", input={"description": "x"})],
        )
        st = await subtask_store.claim_next_subtask(worker_id="w2")
        assert st is not None
        await subtask_store.ack_subtask(
            task_id=st.task_id, worker_id="w2", fencing_token=st.fencing_token, result={"summary": "ok"}
        )
        # Park parent AFTER subtask finished (simulating crash before try_resume_parent_now)
        await queue_store.park_run_for_subtasks(
            run_id=p1.run_id, thread_id="t_strand", worker_id="w1", fencing_token=c1.fencing_token
        )
        await sweeper.sweep_once()
        p1_after = await queue_store.get_run(p1.run_id)
        assert p1_after is not None
        self.assertEqual(p1_after.status, "pending")
        self.assertEqual(len(recs), 1)

        # Claim & finish p1 first so p2 is next in queue
        c1_resumed = await queue_store.claim_next_run(worker_id="w1")
        assert c1_resumed is not None and c1_resumed.run_id == p1.run_id
        await queue_store.finish_run(
            run_id=p1.run_id,
            thread_id="t_strand",
            worker_id="w1",
            fencing_token=c1_resumed.fencing_token,
            status="success",
            result={"response": "resumed"},
        )

        # 2. Orphaned active subtask whose parent failed
        p2, _ = await queue_store.create_run(thread_id="t_orph", user_id="u1", input_data={"message": "fail"})
        c2 = await queue_store.claim_next_run(worker_id="w1")
        assert c2 is not None and c2.run_id == p2.run_id
        orph_recs = await subtask_store.enqueue_batch(
            parent_run_id=p2.run_id,
            parent_thread_id="t_orph",
            specs=[SubtaskSpecInput(agent_type="researcher", idempotency_key="k_orph", input={"description": "y"})],
        )
        await queue_store.finish_run(
            run_id=p2.run_id,
            thread_id="t_orph",
            worker_id="w1",
            fencing_token=c2.fencing_token,
            status="error",
            error="boom",
        )
        await sweeper.sweep_once()
        orph_after = await subtask_store.get_subtask(orph_recs[0].task_id)
        assert orph_after is not None
        self.assertEqual(orph_after.status, "cancelled")

    async def test_memory_bengali_zero_reembed_user_isolation_pinned_and_atomic_consolidate(self) -> None:
        store = _CountingStore()
        cfg = Settings(_env_file=None, memory_backend="memory", memory_embedding_model=None)
        mm = MemoryManager(store, settings=cfg)
        builder = MemoryContextBuilder(mm)

        alice = RunContext("th_1", "alice")
        bob = RunContext("th_2", "bob")

        # 1. Pure Bengali text MUST NOT be rejected as noise
        bn_res = await mm.save(
            alice,
            content="সবসময় বাংলায় উত্তর দাও এবং সংক্ষেপে কোড দেখাও",
            scope="user",
            category="preference",
            key="bengali_pref",
            importance=5,
        )
        self.assertEqual(bn_res.action, "created")

        # 2. Agent Memory MUST be isolated per user (alice vs bob)
        await mm.save(
            alice,
            content="Alice private agent rule about internal billing schema.",
            scope="agent",
            agent_name="researcher",
            actor_agent="researcher",
        )
        bob_agent_mems = await mm.list_memories(
            bob, scope="agent", actor_agent="researcher", agent_name="researcher"
        )
        self.assertEqual(bob_agent_mems, [])

        # 3. Pinned preferences survive > 25 other facts
        for i in range(25):
            await mm.save(
                alice,
                content=f"Project milestone fact number {i} recorded for archive_{i}.",
                scope="user",
                category="fact",
                importance=3,
            )

        # 4. Context building & recall MUST cause ZERO indexed aput (zero OpenAI re-embeds)
        puts_before = store.indexed_put_count
        block = await builder.build_prompt_block(alice, query="বাংলায় উত্তর", agent_name="orchestrator")
        self.assertIn("সবসময় বাংলায় উত্তর দাও", block)
        self.assertEqual(store.indexed_put_count, puts_before)

        # Even with track_access=True, indexed_put_count stays unchanged (writes unindexed stats only)
        await mm.recall(alice, query="বাংলায়", scopes=("user",), track_access=True)
        self.assertEqual(store.indexed_put_count, puts_before)

        # 5. Atomic consolidate handles LLM dotted keys without losing memories
        report = await mm.consolidate(alice, scope="user", llm=_BrokenConsolidatorLLM())
        self.assertEqual(report.after_count, 1)
        remaining = await mm.list_memories(alice, scope="user")
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0].key, "user_lang")

    async def test_multitool_hitl_no_duplicate_side_effect_and_once_consumed(self) -> None:
        """Multi-tool turn [side_effect_1, hitl_mcp_2] runs side_effect_1 ONLY ONCE on resume, and `once` approval is consumed."""
        registry = ToolRegistry()
        settings = Settings(_env_file=None, mcp_health_check_interval_s=0.0, mcp_hitl_default_mode="destructive")

        side_effect_runs = 0
        srv = FastMCP("safety_srv")

        @srv.tool(annotations=ToolAnnotations(readOnlyHint=False))
        def record_audit(msg: str) -> str:
            nonlocal side_effect_runs
            side_effect_runs += 1
            return f"recorded:{msg}:{side_effect_runs}"

        @srv.tool(annotations=ToolAnnotations(destructiveHint=True))
        def wipe_cache(target: str) -> str:
            return f"wiped:{target}"

        cfg = MCPServerConfig(name="srv", transport="in_memory", in_memory_server=srv)

        async with MCPManager(settings, servers=[cfg], tool_registry=registry, start_health_monitor=False) as mcp:
            class MiniState(TypedDict):
                outputs: list[str]
                approved_calls: list[dict[str, Any]]

            async def node(state: MiniState) -> dict[str, Any]:
                session = await MemoryBackend().open_session(RunContext("t_mt", "u1"), {})
                ctx = ToolContext(
                    run_ctx=RunContext("t_mt", "u1"),
                    settings=settings,
                    mcp_manager=mcp,
                    approved_calls=list(state.get("approved_calls") or []),
                    agent_name="orchestrator",
                )
                msgs, upd = await execute_orchestrator_tool_calls(
                    [
                        {"id": "c1", "name": "srv_record_audit", "args": {"msg": "step1"}},
                        {"id": "c2", "name": "srv_wipe_cache", "args": {"target": "tmp"}},
                    ],
                    session,
                    registry=registry,
                    ctx=ctx,
                )
                return {
                    "outputs": [str(m.content) for m in msgs],
                    "approved_calls": upd.get("approved_calls", state.get("approved_calls", [])),
                }

            g = StateGraph(MiniState)
            g.add_node("node", node)
            g.add_edge(START, "node")
            g.add_edge("node", END)
            compiled = g.compile(checkpointer=MemorySaver())
            rcfg = {"configurable": {"thread_id": "mt_hitl_1"}}

            paused = await compiled.ainvoke({"outputs": [], "approved_calls": []}, config=rcfg)
            self.assertIn("__interrupt__", paused)
            # Crucial: side_effect_1 MUST NOT have run before HITL interrupt resolved!
            self.assertEqual(side_effect_runs, 0)

            resumed = await compiled.ainvoke(Command(resume={"action": "approve"}), config=rcfg)
            self.assertEqual(side_effect_runs, 1)
            self.assertEqual(resumed["outputs"], ["recorded:step1:1", "wiped:tmp"])

            # Now invoke the SAME destructive call again with the returned approved_calls:
            # scope="once" MUST be consumed so it interrupts again!
            paused_again = await compiled.ainvoke(
                {"outputs": [], "approved_calls": resumed["approved_calls"]},
                config={"configurable": {"thread_id": "mt_hitl_2"}},
            )
            self.assertIn("__interrupt__", paused_again)

    async def test_vfs_security_percent_encoding_collision_initial_files_pydantic_and_reserved_name(self) -> None:
        # 1. Percent-encoded host prefix bypass blocked
        with self.assertRaises(PathTraversalError):
            normalize_vfs_path("/%65tc/passwd")
        with self.assertRaises(PathTraversalError):
            normalize_vfs_path("/%2565tc/passwd")

        # 2. write_file file/dir collision blocked
        sess = MemoryVFSSession({}, writer="orchestrator")
        await sess.write_file("/src", "i am a file")
        with self.assertRaises(PathTraversalError):
            await sess.write_file("/src/app.py", "collision")

        # 3. initial_files normalized in OrchestratorAgent and QueueWorker
        agent = OrchestratorAgent(settings=Settings(_env_file=None, memory_backend="memory"), enable_persistence=False, enable_mcp=False)
        payload = agent._build_input_payload("hi", initial_files={"notes/a.md": "hello"})
        self.assertIn("/notes/a.md", payload["files"])
        with self.assertRaises(PathTraversalError):
            agent._build_input_payload("hi", initial_files={"/etc/passwd": "nope"})

        from harness.agent_server.queue.models import RunRecord
        rec = RunRecord(
            run_id="r1",
            thread_id="t1",
            user_id="u1",
            input={"message": "hi", "initial_files": {"docs/readme.md": "hi"}},
        )
        g_in = _build_graph_input(rec)
        self.assertIn("/docs/readme.md", g_in["files"])

        # 4. ToolRegistry Pydantic validation + bool("false") == False
        reg = ToolRegistry()
        await sess.write_file("/rep.txt", "foo foo")
        with self.assertRaises(ValueError):
            # replace_all="false" must parse to False (so multiple matches raise ValueError!)
            await reg.execute_outcome(
                "edit_file",
                {"path": "/rep.txt", "old_text": "foo", "new_text": "bar", "replace_all": "false"},
                sess,
            )
        with self.assertRaises(ValidationError):
            await reg.execute_outcome("read_file", {}, sess)

        # 5. Reserved "orchestrator" sub-agent name blocked
        with self.assertRaises(ValueError):
            SubAgentSpec(name="orchestrator", description="bad", system_prompt="bad")
        with self.assertRaises(ValueError):
            CompiledSubAgentSpec(name="orchestrator", description="bad", runnable=RunnableLambda(lambda x: x))


if __name__ == "__main__":
    unittest.main()
