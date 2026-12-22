"""Unit tests for durable QueueStore, per-thread leases, fencing tokens, strict resume, and worker concurrency."""

from __future__ import annotations

import asyncio
import unittest
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from harness.agent_server.pubsub import InMemoryPubSubBroker
from harness.agent_server.queue import (
    InMemoryQueueStore,
    LeaseLostError,
    QueueConflictError,
)
from harness.agent_server.worker import QueueWorker
from harness.core.settings import Settings


class _SlowModel(BaseChatModel):
    delay_s: float = 0.08
    label: str = "ok"

    @property
    def _llm_type(self) -> str:
        return "slow_model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _SlowModel:
        del tools, kwargs
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        del messages, stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.label))])

    async def _agenerate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        del messages, stop, run_manager, kwargs
        await asyncio.sleep(self.delay_s)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.label))])


class TestAgentServerQueueLeasesAndFencing(unittest.IsolatedAsyncioTestCase):
    def test_default_n_jobs_per_worker_is_ten(self) -> None:
        settings = Settings(_env_file=None)
        self.assertEqual(settings.n_jobs_per_worker, 10)
        self.assertEqual(settings.queue_lease_ttl_s, 30.0)
        self.assertEqual(settings.resumable_stream_ttl_seconds, 120)
        self.assertEqual(settings.default_durability, "async")

    async def test_per_thread_mutual_exclusion_and_multitask_strategies(self) -> None:
        store = InMemoryQueueStore()
        await store.setup()

        r1, _ = await store.create_run(thread_id="t_serial", user_id="u1", input_data={"message": "first"})
        r2, _ = await store.create_run(thread_id="t_serial", user_id="u1", input_data={"message": "second"})
        r_other, _ = await store.create_run(thread_id="t_other", user_id="u1", input_data={"message": "parallel"})

        # Claiming first run acquires exclusive lease on t_serial
        c1 = await store.claim_next_run(worker_id="w1", lease_ttl_s=30.0)
        self.assertIsNotNone(c1)
        assert c1 is not None
        self.assertEqual(c1.run_id, r1.run_id)
        self.assertEqual(c1.fencing_token, 1)

        # Second claim skips r2 (same thread t_serial is leased!) and claims r_other instead
        c2 = await store.claim_next_run(worker_id="w2", lease_ttl_s=30.0)
        self.assertIsNotNone(c2)
        assert c2 is not None
        self.assertEqual(c2.run_id, r_other.run_id)
        self.assertEqual(c2.fencing_token, 1)

        # Third claim returns None because t_serial is still leased
        self.assertIsNone(await store.claim_next_run(worker_id="w3", lease_ttl_s=30.0))

        # multitask_strategy='reject' fails while t_serial is active
        with self.assertRaises(QueueConflictError):
            await store.create_run(
                thread_id="t_serial",
                user_id="u1",
                input_data={"message": "rejected"},
                multitask_strategy="reject",
            )

        # Finishing r1 releases t_serial lease so r2 can now be claimed with fencing_token=2
        await store.finish_run(
            run_id=c1.run_id,
            thread_id="t_serial",
            worker_id="w1",
            fencing_token=c1.fencing_token,
            status="success",
            result={"response": "done 1"},
        )
        c3 = await store.claim_next_run(worker_id="w1", lease_ttl_s=30.0)
        self.assertIsNotNone(c3)
        assert c3 is not None
        self.assertEqual(c3.run_id, r2.run_id)
        self.assertEqual(c3.fencing_token, 2)

        # multitask_strategy='interrupt' cancels pending runs and returns running IDs to cancel
        r_pending, _ = await store.create_run(
            thread_id="t_serial",
            user_id="u1",
            input_data={"message": "queued_pending"},
            multitask_strategy="enqueue",
        )
        r_new, cancel_ids = await store.create_run(
            thread_id="t_serial",
            user_id="u1",
            input_data={"message": "interrupt_now"},
            multitask_strategy="interrupt",
        )
        self.assertEqual(cancel_ids, [r2.run_id])
        pending_after = await store.get_run(r_pending.run_id)
        assert pending_after is not None
        self.assertEqual(pending_after.status, "cancelled")
        self.assertEqual(r_new.status, "pending")

    async def test_fencing_token_blocks_stale_worker_overwrite(self) -> None:
        store = InMemoryQueueStore()
        await store.setup()

        run, _ = await store.create_run(
            thread_id="t_fence",
            user_id="u1",
            input_data={"message": "work"},
            max_attempts=3,
        )

        # Worker A claims run with short TTL and fencing_token=1
        claimed_a = await store.claim_next_run(worker_id="worker_A", lease_ttl_s=0.05)
        assert claimed_a is not None
        self.assertEqual(claimed_a.fencing_token, 1)
        self.assertEqual(claimed_a.attempt, 1)

        # Simulate Worker A pausing beyond lease TTL
        await asyncio.sleep(0.08)

        # Worker B reclaims the expired run with monotonically higher fencing_token=2
        claimed_b = await store.claim_next_run(worker_id="worker_B", lease_ttl_s=30.0)
        assert claimed_b is not None
        self.assertEqual(claimed_b.run_id, run.run_id)
        self.assertEqual(claimed_b.worker_id, "worker_B")
        self.assertEqual(claimed_b.fencing_token, 2)
        self.assertEqual(claimed_b.attempt, 2)

        # Stale Worker A CANNOT renew lease
        renewed_a = await store.renew_lease(
            run_id=run.run_id,
            thread_id="t_fence",
            worker_id="worker_A",
            fencing_token=1,
            lease_ttl_s=30.0,
        )
        self.assertFalse(renewed_a)

        # Stale Worker A CANNOT overwrite Worker B's run with finish_run
        with self.assertRaises(LeaseLostError):
            await store.finish_run(
                run_id=run.run_id,
                thread_id="t_fence",
                worker_id="worker_A",
                fencing_token=1,
                status="error",
                error="stale error from worker_A",
            )

        # Stale Worker A CANNOT release Worker B's lease
        released_a = await store.release_lease(
            thread_id="t_fence",
            run_id=run.run_id,
            worker_id="worker_A",
            fencing_token=1,
        )
        self.assertFalse(released_a)

        # Verify run is still owned by worker_B and running
        mid = await store.get_run(run.run_id)
        assert mid is not None
        self.assertEqual(mid.status, "running")
        self.assertEqual(mid.worker_id, "worker_B")
        self.assertEqual(mid.fencing_token, 2)

        # Worker B finishes cleanly with fencing_token=2
        done = await store.finish_run(
            run_id=run.run_id,
            thread_id="t_fence",
            worker_id="worker_B",
            fencing_token=2,
            status="success",
            result={"response": "winner is worker_B"},
        )
        self.assertEqual(done.status, "success")
        self.assertEqual(done.result, {"response": "winner is worker_B"})

    async def test_strict_resume_validation_rules(self) -> None:
        store = InMemoryQueueStore()
        await store.setup()

        r1, _ = await store.create_run(thread_id="t_res", user_id="u1", input_data={"message": "go"})
        c1 = await store.claim_next_run(worker_id="w1")
        assert c1 is not None

        # Cannot resume while run is still running
        with self.assertRaises(QueueConflictError):
            await store.create_run(
                thread_id="t_res",
                user_id="u1",
                command={"resume": {"action": "approve"}},
                resumed_from_run_id=r1.run_id,
                strict_resume=True,
            )

        # Mark r1 interrupted with an explicit interrupt id
        await store.finish_run(
            run_id=r1.run_id,
            thread_id="t_res",
            worker_id="w1",
            fencing_token=c1.fencing_token,
            status="interrupted",
            interrupts=[{"id": "int_1", "value": {"type": "mcp_tool_approval"}}],
        )

        # Unknown interrupt id key rejected under strict_resume
        with self.assertRaises(QueueConflictError):
            await store.create_run(
                thread_id="t_res",
                user_id="u1",
                command={"resume": {"wrong_int_id": {"action": "approve"}}},
                resumed_from_run_id=r1.run_id,
                strict_resume=True,
            )

        # Valid resume succeeds
        r2, _ = await store.create_run(
            thread_id="t_res",
            user_id="u1",
            command={"resume": {"action": "approve"}},
            resumed_from_run_id=r1.run_id,
            strict_resume=True,
        )
        self.assertEqual(r2.resumed_from_run_id, r1.run_id)

        # Duplicate resume of the same interrupted run is rejected
        with self.assertRaises(QueueConflictError):
            await store.create_run(
                thread_id="t_res",
                user_id="u1",
                command={"resume": {"action": "approve"}},
                resumed_from_run_id=r1.run_id,
                strict_resume=True,
            )

    async def test_worker_respects_n_jobs_per_worker_concurrency_cap(self) -> None:
        store = InMemoryQueueStore()
        broker = InMemoryPubSubBroker()
        settings = Settings(
            _env_file=None,
            agent_server_backend="memory",
            memory_backend="memory",
            memory_embedding_model=None,
            n_jobs_per_worker=3,
            queue_poll_interval_s=0.05,
        )
        worker = QueueWorker(
            settings=settings,
            n_jobs_per_worker=3,
            queue_store=store,
            pubsub_broker=broker,
            checkpointer=MemorySaver(),
            store=InMemoryStore(),
            model_resolver=_SlowModel(delay_s=0.08, label="parallel_ok"),
            enable_mcp=False,
        )

        # Enqueue 6 independent threads
        run_ids: list[str] = []
        for idx in range(6):
            rec, _ = await store.create_run(
                thread_id=f"t_conc_{idx}",
                user_id="u1",
                input_data={"message": f"job {idx}"},
            )
            run_ids.append(rec.run_id)

        async with worker:
            loop_task = asyncio.create_task(worker.run_forever())
            try:
                for _ in range(80):
                    statuses = [(await store.get_run(rid)).status for rid in run_ids]  # type: ignore[union-attr]
                    if all(s == "success" for s in statuses):
                        break
                    await asyncio.sleep(0.03)
            finally:
                worker.request_stop()
                await loop_task

        self.assertEqual(worker.max_observed_concurrency, 3)
        for rid in run_ids:
            final_rec = await store.get_run(rid)
            assert final_rec is not None
            self.assertEqual(final_rec.status, "success")


if __name__ == "__main__":
    unittest.main()
