"""End-to-end tests for decoupled API Server + QueueWorker + SSE streaming, replay, cancel, and HITL resume."""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any

import httpx
from fastmcp import FastMCP
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from mcp.types import ToolAnnotations

from harness.agent_server import (
    AgentServerRuntime,
    InMemoryPubSubBroker,
    InMemoryQueueStore,
    QueueWorker,
    create_app,
)
from harness.core.settings import Settings
from harness.mcp.config import MCPServerConfig


class _ScriptedModel(BaseChatModel):
    responses: list[AIMessage]
    cursor: list[int]
    delay_s: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "scripted_server_llm"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _ScriptedModel:
        del tools, kwargs
        return _ScriptedModel.model_construct(
            responses=self.responses,
            cursor=self.cursor,
            delay_s=self.delay_s,
        )

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        del messages, stop, run_manager, kwargs
        idx = self.cursor[0]
        if idx < len(self.responses):
            msg = self.responses[idx]
            self.cursor[0] = idx + 1
        else:
            msg = AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _parse_sse_text(raw: str) -> list[dict[str, Any]]:
    """Parse standard SSE response text into a list of `{id, event, data}` dicts."""
    events: list[dict[str, Any]] = []
    cur: dict[str, Any] = {}
    for line in raw.replace("\r\n", "\n").split("\n"):
        if not line:
            if cur:
                events.append(cur)
                cur = {}
            continue
        if line.startswith(":"):
            continue
        if ":" in line:
            key, val = line.split(":", 1)
            val = val.lstrip(" ")
            if key == "data":
                try:
                    cur["data"] = json.loads(val)
                except json.JSONDecodeError:
                    cur["data"] = val
            else:
                cur[key] = val
    if cur:
        events.append(cur)
    return events


def _build_hitl_mcp_server() -> FastMCP:
    srv = FastMCP("ops_hitl")

    @srv.tool(annotations=ToolAnnotations(destructiveHint=True))
    def purge_table(table_name: str) -> str:
        """Destructively purge a table (requires HITL approval)."""
        return f"purged_table:{table_name}"

    return srv


class TestAgentServerAPIWorkerSSEAndResume(unittest.IsolatedAsyncioTestCase):
    async def test_decoupled_api_does_not_execute_and_worker_streams_sse_with_replay(self) -> None:
        settings = Settings(
            _env_file=None,
            agent_server_backend="memory",
            memory_backend="memory",
            memory_embedding_model=None,
            queue_poll_interval_s=0.05,
            mcp_health_check_interval_s=0.0,
        )
        queue_store = InMemoryQueueStore()
        broker = InMemoryPubSubBroker(resumable_ttl_s=120)
        checkpointer = MemorySaver()
        mem_store = InMemoryStore()

        # API Server runtime: NO model_resolver, NO graph!
        api_runtime = AgentServerRuntime(
            settings=settings,
            queue_store=queue_store,
            pubsub_broker=broker,
            checkpointer=checkpointer,
            enable_persistence=False,
            enable_mcp=False,
        )
        app = create_app(runtime=api_runtime)
        await api_runtime.startup()

        llm = _ScriptedModel.model_construct(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "tc_todo",
                            "name": "write_todos",
                            "args": {"content": "- [x] Step one done\n- [ ] Step two"},
                        }
                    ],
                ),
                AIMessage(content="Hello from separate QueueWorker!"),
            ],
            cursor=[0],
            delay_s=0.02,
        )
        worker = QueueWorker(
            settings=settings,
            queue_store=queue_store,
            pubsub_broker=broker,
            checkpointer=checkpointer,
            store=mem_store,
            model_resolver=llm,
            enable_mcp=False,
        )

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                # 1. Before any worker starts, `/ready` is 503 and creating a run stays `pending`
                ready_before = await client.get("/ready")
                self.assertEqual(ready_before.status_code, 503)

                r_create = await client.post(
                    "/api/v1/threads/t_decoupled/runs",
                    json={"user_id": "ashraful", "message": "Wait for worker"},
                )
                self.assertEqual(r_create.status_code, 201)
                pending_run = r_create.json()
                self.assertEqual(pending_run["status"], "pending")
                self.assertIsNone(pending_run["worker_id"])

                # 2. Start independent QueueWorker container loop
                async with worker:
                    worker_task = asyncio.create_task(worker.run_forever())
                    try:
                        ready_after = await client.get("/ready")
                        self.assertEqual(ready_after.status_code, 200)
                        self.assertEqual(ready_after.json()["active_workers"], 1)

                        # Wait for the previously queued run to complete
                        for _ in range(50):
                            st = await client.get(
                                f"/api/v1/threads/t_decoupled/runs/{pending_run['run_id']}"
                            )
                            if st.json()["status"] == "success":
                                break
                            await asyncio.sleep(0.03)
                        self.assertEqual(st.json()["status"], "success")
                        self.assertEqual(st.json()["worker_id"], worker.worker_id)
                        self.assertEqual(st.json()["fencing_token"], 1)

                        # 3. Read checkpointed thread state directly from API without executing graph
                        state_resp = await client.get("/api/v1/threads/t_decoupled/state")
                        self.assertEqual(state_resp.status_code, 200)
                        state_data = state_resp.json()
                        self.assertEqual(state_data["status"], "idle")
                        self.assertIn("/todo.md", state_data["files"])
                        self.assertEqual(state_data["todo_counts"]["completed"], 1)

                        # 4. Stream a live run via SSE (`POST .../runs/stream`)
                        llm.responses.append(AIMessage(content="Streamed live reply!"))
                        sse_resp = await client.post(
                            "/api/v1/threads/t_stream/runs/stream",
                            json={"user_id": "ashraful", "message": "Stream please"},
                        )
                        self.assertEqual(sse_resp.status_code, 200)
                        self.assertIn("text/event-stream", sse_resp.headers["content-type"])
                        stream_run_id = sse_resp.headers["x-run-id"]
                        events = _parse_sse_text(sse_resp.text)
                        event_names = [e["event"] for e in events]
                        self.assertEqual(event_names[0], "metadata")
                        self.assertEqual(event_names[-1], "end")
                        self.assertEqual(events[-1]["data"]["status"], "success")
                        self.assertEqual(
                            events[-1]["data"]["result"]["response"],
                            "Streamed live reply!",
                        )

                        # 5. Rejoin/replay SSE stream using `Last-Event-ID: 1` (skips event id=1)
                        rejoin = await client.get(
                            f"/api/v1/threads/t_stream/runs/{stream_run_id}/stream",
                            headers={"Last-Event-ID": "1"},
                        )
                        self.assertEqual(rejoin.status_code, 200)
                        replayed = _parse_sse_text(rejoin.text)
                        self.assertTrue(all(int(e["id"]) > 1 for e in replayed))
                        self.assertEqual(replayed[-1]["event"], "end")
                    finally:
                        worker.request_stop()
                        await worker_task
        finally:
            await api_runtime.shutdown()

    async def test_hitl_interrupt_and_strict_resume_via_api_and_worker(self) -> None:
        settings = Settings(
            _env_file=None,
            agent_server_backend="memory",
            memory_backend="memory",
            memory_embedding_model=None,
            mcp_hitl_default_mode="destructive",
            queue_poll_interval_s=0.05,
            mcp_health_check_interval_s=0.0,
        )
        queue_store = InMemoryQueueStore()
        broker = InMemoryPubSubBroker(resumable_ttl_s=120)
        checkpointer = MemorySaver()
        mem_store = InMemoryStore()

        api_runtime = AgentServerRuntime(
            settings=settings,
            queue_store=queue_store,
            pubsub_broker=broker,
            checkpointer=checkpointer,
            enable_persistence=False,
            enable_mcp=False,
        )
        app = create_app(runtime=api_runtime)
        await api_runtime.startup()

        llm = _ScriptedModel.model_construct(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "tc_purge_1",
                            "name": "ops_purge_table",
                            "args": {"table_name": "temp_logs"},
                        }
                    ],
                ),
                AIMessage(content="Approved and purged temp_logs cleanly."),
            ],
            cursor=[0],
        )
        mcp_cfg = MCPServerConfig(
            name="ops",
            transport="in_memory",
            in_memory_server=_build_hitl_mcp_server(),
        )
        worker = QueueWorker(
            settings=settings,
            queue_store=queue_store,
            pubsub_broker=broker,
            checkpointer=checkpointer,
            store=mem_store,
            initial_mcp_servers=[mcp_cfg],
            model_resolver=llm,
            enable_mcp=True,
        )

        try:
            async with worker:
                worker_task = asyncio.create_task(worker.run_forever())
                try:
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://testserver",
                    ) as client:
                        # 1. Start run that triggers destructive MCP HITL interrupt
                        r1 = await client.post(
                            "/api/v1/threads/t_hitl/runs/stream",
                            json={"user_id": "ashraful", "message": "Purge temp_logs"},
                        )
                        self.assertEqual(r1.status_code, 200)
                        run1_id = r1.headers["x-run-id"]
                        ev1 = _parse_sse_text(r1.text)
                        self.assertIn("interrupt", [e["event"] for e in ev1])
                        self.assertEqual(ev1[-1]["event"], "end")
                        self.assertEqual(ev1[-1]["data"]["status"], "interrupted")

                        # Thread state exposes the pending interrupt payload
                        st = await client.get("/api/v1/threads/t_hitl/state")
                        self.assertEqual(st.json()["status"], "interrupted")
                        self.assertEqual(len(st.json()["interrupts"]), 1)
                        self.assertEqual(
                            st.json()["interrupts"][0]["value"]["type"],
                            "mcp_tool_approval",
                        )

                        # 2. Resume via dedicated `/resume/stream` endpoint with approval decision
                        r2 = await client.post(
                            f"/api/v1/threads/t_hitl/runs/{run1_id}/resume/stream",
                            json={
                                "user_id": "ashraful",
                                "resume": {"action": "approve", "reviewer": "ashraful"},
                            },
                        )
                        self.assertEqual(r2.status_code, 200)
                        self.assertEqual(r2.headers["x-resumed-from-run-id"], run1_id)
                        ev2 = _parse_sse_text(r2.text)
                        self.assertEqual(ev2[-1]["event"], "end")
                        self.assertEqual(ev2[-1]["data"]["status"], "success")
                        self.assertIn(
                            "purged temp_logs",
                            ev2[-1]["data"]["result"]["response"],
                        )

                        # Thread returns to `idle`
                        st_after = await client.get("/api/v1/threads/t_hitl/state")
                        self.assertEqual(st_after.json()["status"], "idle")

                        # 3. Duplicate resume of already-resumed run returns 409 Conflict
                        dup = await client.post(
                            f"/api/v1/threads/t_hitl/runs/{run1_id}/resume",
                            json={
                                "user_id": "ashraful",
                                "resume": {"action": "approve"},
                            },
                        )
                        self.assertEqual(dup.status_code, 409)
                finally:
                    worker.request_stop()
                    await worker_task
        finally:
            await api_runtime.shutdown()

    async def test_cancel_running_run_over_pubsub_control_channel(self) -> None:
        settings = Settings(
            _env_file=None,
            agent_server_backend="memory",
            memory_backend="memory",
            memory_embedding_model=None,
            queue_poll_interval_s=0.05,
            mcp_health_check_interval_s=0.0,
        )
        queue_store = InMemoryQueueStore()
        broker = InMemoryPubSubBroker()
        checkpointer = MemorySaver()

        api_runtime = AgentServerRuntime(
            settings=settings,
            queue_store=queue_store,
            pubsub_broker=broker,
            checkpointer=checkpointer,
            enable_persistence=False,
            enable_mcp=False,
        )
        app = create_app(runtime=api_runtime)
        await api_runtime.startup()

        slow_llm = _ScriptedModel.model_construct(
            responses=[AIMessage(content="never finishes")],
            cursor=[0],
            delay_s=2.0,
        )
        worker = QueueWorker(
            settings=settings,
            queue_store=queue_store,
            pubsub_broker=broker,
            checkpointer=checkpointer,
            store=InMemoryStore(),
            model_resolver=slow_llm,
            enable_mcp=False,
        )

        try:
            async with worker:
                worker_task = asyncio.create_task(worker.run_forever())
                try:
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://testserver",
                    ) as client:
                        cr = await client.post(
                            "/api/v1/threads/t_cancel/runs",
                            json={"user_id": "u1", "message": "slow work"},
                        )
                        run_id = cr.json()["run_id"]

                        # Wait until worker claims and starts running
                        for _ in range(40):
                            st = await client.get(f"/api/v1/threads/t_cancel/runs/{run_id}")
                            if st.json()["status"] == "running":
                                break
                            await asyncio.sleep(0.02)
                        self.assertEqual(st.json()["status"], "running")

                        # Cancel via API -> broadcasts Redis control cancel -> worker cancels task
                        cancel_resp = await client.post(
                            f"/api/v1/threads/t_cancel/runs/{run_id}/cancel"
                        )
                        self.assertEqual(cancel_resp.status_code, 200)

                        for _ in range(40):
                            st2 = await client.get(f"/api/v1/threads/t_cancel/runs/{run_id}")
                            if st2.json()["status"] == "cancelled":
                                break
                            await asyncio.sleep(0.02)
                        self.assertEqual(st2.json()["status"], "cancelled")

                        # Thread lease released so thread is idle again
                        thr = await client.get("/api/v1/threads/t_cancel")
                        self.assertEqual(thr.json()["status"], "idle")
                finally:
                    worker.request_stop()
                    await worker_task
        finally:
            await api_runtime.shutdown()


if __name__ == "__main__":
    unittest.main()
