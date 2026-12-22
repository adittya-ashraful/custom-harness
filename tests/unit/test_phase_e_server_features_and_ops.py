"""Phase E tests: wait/join, Idempotency-Key, timeouts, parent retries, webhooks, crons, assistants, threads search/delete/state, and Prometheus /metrics."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from harness.agent_server.app import create_app
from harness.agent_server.metrics import (
    StructuredJSONFormatter,
    bind_log_context,
    reset_log_context,
)
from harness.agent_server.pubsub.memory import InMemoryPubSubBroker
from harness.agent_server.queue.memory import InMemoryQueueStore
from harness.agent_server.routers.crons import compute_next_cron_run
from harness.agent_server.runtime import AgentServerRuntime
from harness.agent_server.subtasks.models import SubtaskSpecInput
from harness.agent_server.subtasks.store import InMemorySubtaskStore
from harness.agent_server.worker import QueueWorker
from harness.core.settings import Settings


class _ScriptedChatModel(BaseChatModel):
    responses: list[AIMessage]
    delay_s: float = 0.0
    fail_first_transient: bool = False
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted_phase_e"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _ScriptedChatModel:
        del tools, kwargs
        return self

    def _generate(self, messages: Any, **kwargs: Any) -> ChatResult:
        del messages, kwargs
        idx = min(self.call_count, len(self.responses) - 1)
        self.call_count += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[idx])])

    async def _agenerate(self, messages: Any, **kwargs: Any) -> ChatResult:
        del messages, kwargs
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        self.call_count += 1
        if self.fail_first_transient and self.call_count == 1:
            raise ConnectionError("Simulated 503 upstream disconnect")
        idx = min(self.call_count - 1, len(self.responses) - 1)
        return ChatResult(generations=[ChatGeneration(message=self.responses[idx])])


def _SlowModel(delay_s: float = 0.6) -> _ScriptedChatModel:
    return _ScriptedChatModel(responses=[AIMessage(content="slow done")], delay_s=delay_s)


def _TransientFlakyModel() -> _ScriptedChatModel:
    return _ScriptedChatModel(
        responses=[
            AIMessage(content="unused"),
            AIMessage(content="recovered after transient error"),
        ],
        fail_first_transient=True,
    )


def _make_runtime_and_worker(
    *,
    model: Any | None = None,
    settings: Settings | None = None,
    webhook_transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[AgentServerRuntime, QueueWorker]:
    cfg = settings or Settings(
        agent_server_backend="memory",
        run_retry_base_delay_s=0.02,
        queue_poll_interval_s=0.05,
        cron_poll_interval_s=0.5,
    )
    q = InMemoryQueueStore()
    st = InMemorySubtaskStore()
    b = InMemoryPubSubBroker(resumable_ttl_s=60)
    cp = MemorySaver()
    store = InMemoryStore()
    runtime = AgentServerRuntime(
        settings=cfg,
        checkpointer=cp,
        store=store,
        queue_store=q,
        subtask_store=st,
        pubsub_broker=b,
        enable_persistence=False,
        enable_mcp=False,
    )
    worker = QueueWorker(
        settings=cfg,
        queue_store=q,
        subtask_store=st,
        pubsub_broker=b,
        checkpointer=cp,
        store=store,
        model_resolver=model or _ScriptedChatModel(responses=[AIMessage(content="ok")]),
        enable_mcp=False,
        webhook_transport=webhook_transport,
    )
    return runtime, worker


@pytest.mark.asyncio
async def test_wait_join_idempotency_rollback_and_webhook() -> None:
    captured_webhooks: list[dict[str, Any]] = []

    def _webhook_handler(request: httpx.Request) -> httpx.Response:
        captured_webhooks.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(200, json={"ok": True})

    cfg = Settings(
        agent_server_backend="memory",
        mcp_allow_private_urls=False,
        queue_poll_interval_s=0.05,
    )
    model = _ScriptedChatModel(responses=[AIMessage(content="hello wait"), AIMessage(content="hello join")])
    runtime, worker = _make_runtime_and_worker(
        model=model,
        settings=cfg,
        webhook_transport=httpx.MockTransport(_webhook_handler),
    )
    app = create_app(runtime=runtime, enable_mcp=False)

    async with runtime, worker:
        worker_task = asyncio.create_task(worker.run_forever())
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                # 1. Idempotency-Key deduplication
                r1 = await client.post(
                    "/api/v1/threads/thr_idem/runs",
                    json={"message": "hello"},
                    headers={"Idempotency-Key": "req-abc-123"},
                )
                r2 = await client.post(
                    "/api/v1/threads/thr_idem/runs",
                    json={"message": "hello duplicate"},
                    headers={"Idempotency-Key": "req-abc-123"},
                )
                assert r1.status_code == 201
                assert r2.status_code == 201
                assert r1.json()["run_id"] == r2.json()["run_id"]

                # Join the idempotent run to completion
                joined = await client.get(
                    f"/api/v1/threads/thr_idem/runs/{r1.json()['run_id']}/join?wait_timeout_s=5"
                )
                assert joined.status_code == 200
                assert joined.json()["status"] == "success"

                # 2. POST /runs/wait + webhook delivery + traceparent propagation
                waited = await client.post(
                    "/api/v1/threads/thr_wait/runs/wait?wait_timeout_s=5",
                    json={
                        "message": "run with webhook",
                        "webhook_url": "https://93.184.216.34/hooks/harness",
                    },
                    headers={"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"},
                )
                assert waited.status_code == 200
                assert waited.json()["status"] == "success"
                assert waited.headers.get("traceparent", "").startswith("00-4bf92f3577")

                # Allow tiny beat for post-finish webhook delivery in finally block
                for _ in range(40):
                    if captured_webhooks:
                        break
                    await asyncio.sleep(0.02)
                assert len(captured_webhooks) == 1
                assert captured_webhooks[0]["body"]["status"] == "success"
                assert captured_webhooks[0]["body"]["run_id"] == waited.json()["run_id"]
                assert captured_webhooks[0]["headers"].get("traceparent", "").startswith("00-4bf92f3577")

                # 3. Private SSRF webhook blocked when mcp_allow_private_urls=False
                ssrf_resp = await client.post(
                    "/api/v1/threads/thr_ssrf/runs",
                    json={"message": "hi", "webhook_url": "http://127.0.0.1:9999/steal"},
                )
                assert ssrf_resp.status_code == 403

                # 4. multitask_strategy="rollback" cancels queued pending run on same thread
                delayed, _ = await runtime.queue_store.create_run(
                    thread_id="thr_rb",
                    input_data={"message": "old"},
                    after_seconds=60.0,
                )
                rb_resp = await client.post(
                    "/api/v1/threads/thr_rb/runs",
                    json={"message": "replacement", "multitask_strategy": "rollback"},
                )
                assert rb_resp.status_code == 201
                old_after = await runtime.queue_store.get_run(delayed.run_id)
                assert old_after is not None and old_after.status == "cancelled"
                assert "Rolled back" in (old_after.error or "")
        finally:
            worker.request_stop()
            await worker_task


@pytest.mark.asyncio
async def test_run_timeout_and_transient_parent_retry() -> None:
    # Part 1: Run-level timeout -> status="timeout"
    runtime_t, worker_t = _make_runtime_and_worker(model=_SlowModel(delay_s=0.6))
    async with runtime_t, worker_t:
        run, _ = await runtime_t.queue_store.create_run(
            thread_id="thr_timeout",
            input_data={"message": "too slow"},
            config={"timeout_s": 0.12},
        )
        await worker_t.drain_available_once()
        await asyncio.gather(*worker_t._running_tasks.values())
        final_t = await runtime_t.queue_store.get_run(run.run_id)
        assert final_t is not None
        assert final_t.status == "timeout"
        assert "exceeded timeout" in (final_t.error or "")

    # Part 2: Transient parent error retries with backoff and succeeds on attempt 2
    flaky = _TransientFlakyModel()
    runtime_r, worker_r = _make_runtime_and_worker(model=flaky)
    async with runtime_r, worker_r:
        run_r, _ = await runtime_r.queue_store.create_run(
            thread_id="thr_retry",
            input_data={"message": "flaky run"},
            max_attempts=3,
        )
        await worker_r.drain_available_once()
        await asyncio.gather(*worker_r._running_tasks.values())
        mid = await runtime_r.queue_store.get_run(run_r.run_id)
        assert mid is not None
        assert mid.status == "pending"
        assert mid.attempt == 1

        # Wait past short 0.02s backoff and execute attempt 2
        await asyncio.sleep(0.05)
        await worker_r.drain_available_once()
        await asyncio.gather(*worker_r._running_tasks.values())
        done = await runtime_r.queue_store.get_run(run_r.run_id)
        assert done is not None
        assert done.status == "success"
        assert done.attempt == 2
        assert done.result is not None
        assert "recovered" in done.result["response"]


@pytest.mark.asyncio
async def test_crons_assistants_threads_search_delete_state_subtask_ops_and_metrics() -> None:
    # Verify cron next-run parsing
    base = datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)
    assert compute_next_cron_run("@every 30s", base) == base + timedelta(seconds=30)
    assert compute_next_cron_run("@hourly", base) == datetime(2026, 6, 1, 11, 0, 0, tzinfo=UTC)
    assert compute_next_cron_run("*/15 * * * *", base) == datetime(2026, 6, 1, 10, 15, 0, tzinfo=UTC)

    runtime, worker = _make_runtime_and_worker()
    app = create_app(runtime=runtime, enable_mcp=False)

    async with runtime, worker:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # Assistants CRUD
            a_list = await client.get("/api/v1/assistants")
            assert a_list.status_code == 200
            assert any(a["graph_id"] == "orchestrator" for a in a_list.json())

            a_create = await client.post(
                "/api/v1/assistants",
                json={"graph_id": "custom_analyst", "name": "Analyst", "description": "Custom graph"},
            )
            assert a_create.status_code == 201
            bad_graph = await client.post(
                "/api/v1/threads/thr_g/runs",
                json={"message": "hi", "graph_id": "does_not_exist"},
            )
            assert bad_graph.status_code == 404
            del_builtin = await client.delete("/api/v1/assistants/orchestrator")
            assert del_builtin.status_code == 400
            del_custom = await client.delete("/api/v1/assistants/custom_analyst")
            assert del_custom.status_code == 200

            # Threads search, state update, and delete
            await client.post(
                "/api/v1/threads",
                json={"thread_id": "thr_s1", "user_id": "alice", "metadata": {"env": "prod", "tier": "vip"}},
            )
            await client.post(
                "/api/v1/threads",
                json={"thread_id": "thr_s2", "user_id": "alice", "metadata": {"env": "dev"}},
            )
            searched = await client.post(
                "/api/v1/threads/search",
                json={"user_id": "alice", "metadata": {"env": "prod"}},
            )
            assert searched.status_code == 200
            assert [t["thread_id"] for t in searched.json()] == ["thr_s1"]

            state_upd = await client.post(
                "/api/v1/threads/thr_s1/state",
                json={"user_id": "alice", "values": {"summary": "manual branch edit"}},
            )
            assert state_upd.status_code == 202
            await worker.drain_available_once()
            await asyncio.gather(*worker._running_tasks.values())
            st_after = await client.get("/api/v1/threads/thr_s1/state")
            assert st_after.status_code == 200
            assert st_after.json()["summary"] == "manual branch edit"

            deleted = await client.delete("/api/v1/threads/thr_s2")
            assert deleted.status_code == 200
            assert (await client.get("/api/v1/threads/thr_s2")).status_code == 404

            # Single subtask GET / cancel / retry endpoints
            run_p, _ = await runtime.queue_store.create_run(
                thread_id="thr_s1",
                user_id="alice",
                input_data={"message": "parent"},
            )
            sub_recs = await runtime.subtask_store.enqueue_batch(
                parent_run_id=run_p.run_id,
                parent_thread_id="thr_s1",
                specs=[
                    SubtaskSpecInput(
                        agent_type="researcher",
                        idempotency_key="sub-1",
                        input={"description": "check data"},
                    )
                ],
            )
            st_id = str(sub_recs[0].task_id)
            st_get = await client.get(f"/api/v1/threads/thr_s1/runs/{run_p.run_id}/subtasks/{st_id}")
            assert st_get.status_code == 200
            assert st_get.json()["status"] == "pending"

            st_cancel = await client.post(
                f"/api/v1/threads/thr_s1/runs/{run_p.run_id}/subtasks/{st_id}/cancel"
            )
            assert st_cancel.status_code == 200
            assert st_cancel.json()["status"] == "cancelled"

            st_retry = await client.post(
                f"/api/v1/threads/thr_s1/runs/{run_p.run_id}/subtasks/{st_id}/retry"
            )
            assert st_retry.status_code == 200
            assert st_retry.json()["status"] == "pending"

            # Crons CRUD + manual trigger + due scheduler tick
            c_resp = await client.post(
                "/api/v1/crons",
                json={"schedule": "@every 60s", "user_id": "alice", "message": "nightly report"},
            )
            assert c_resp.status_code == 201
            cid = c_resp.json()["cron_id"]

            trig = await client.post(f"/api/v1/crons/{cid}/trigger")
            assert trig.status_code == 201
            assert trig.json()["status"] == "pending"

            # Force cron due in store and tick worker
            runtime.queue_store._crons[cid].next_run_at = datetime.now(UTC) - timedelta(seconds=5)  # type: ignore[attr-defined]
            enqueued = await worker.tick_crons_once()
            assert len(enqueued) == 1
            assert enqueued[0].config.get("cron_id") == cid

            assert (await client.delete(f"/api/v1/crons/{cid}")).status_code == 200

            # Prometheus /metrics endpoint & structured JSON formatter
            m_resp = await client.get("/metrics")
            assert m_resp.status_code == 200
            assert "harness_http_requests_total" in m_resp.text
            assert "harness_uptime_seconds" in m_resp.text

            tokens = bind_log_context(run_id="run_x", thread_id="thr_x", traceparent="00-abc-def-01")
            try:
                rec = logging.LogRecord("harness.test", logging.INFO, __file__, 1, "hello %s", ("world",), None)
                line = json.loads(StructuredJSONFormatter().format(rec))
                assert line["run_id"] == "run_x"
                assert line["thread_id"] == "thr_x"
                assert line["traceparent"] == "00-abc-def-01"
                assert line["message"] == "hello world"
            finally:
                reset_log_context(tokens)

            # /ready returns 503 if queue_store fails (DB outage)
            async def _boom(**_: Any) -> Any:
                raise RuntimeError("postgres unreachable")

            runtime.queue_store.list_active_workers = _boom  # type: ignore[method-assign]
            ready_resp = await client.get("/ready")
            assert ready_resp.status_code == 503
            assert ready_resp.json()["db_ok"] is False
