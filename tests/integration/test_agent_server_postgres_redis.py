"""Optional live integration tests for PostgresQueueStore, PostgresSubtaskStore, Migrations, and RedisPubSubBroker."""

from __future__ import annotations

import asyncio
import os
import unittest
import uuid

from harness.agent_server.migrate import run_migrations
from harness.agent_server.pubsub import RedisPubSubBroker
from harness.agent_server.queue import LeaseLostError, PostgresQueueStore
from harness.agent_server.routers.runs import _sse_event_generator
from harness.agent_server.runtime import AgentServerRuntime
from harness.agent_server.subtasks.models import SubtaskSpecInput
from harness.agent_server.subtasks.store import PostgresSubtaskStore
from harness.core.settings import Settings
from harness.memory.checkpointer import create_postgres_pool


class _DummyRequest:
    async def is_disconnected(self) -> bool:
        return False


@unittest.skipUnless(
    os.getenv("RUN_LIVE_SERVER_TESTS") == "1",
    "Set RUN_LIVE_SERVER_TESTS=1 with DATABASE_URL and REDIS_URL to run live Postgres+Redis tests.",
)
class TestLiveAgentServerPostgresRedis(unittest.IsolatedAsyncioTestCase):
    async def test_postgres_queue_fencing_and_redis_pubsub_replay(self) -> None:
        settings = Settings()
        db_uri = settings.require_db_uri()
        assert settings.redis_url is not None, "REDIS_URL must be set for live server tests."

        applied = await run_migrations(settings)
        self.assertGreaterEqual(len(applied), 3)

        pool = create_postgres_pool(db_uri, max_size=5)
        await pool.open(wait=True)
        qstore = PostgresQueueStore(pool)
        broker = RedisPubSubBroker(settings.redis_url.get_secret_value(), resumable_ttl_s=60)

        tid = f"live_thr_{uuid.uuid4().hex[:10]}"
        try:
            await qstore.setup()
            self.assertTrue(await broker.ping())

            run, _ = await qstore.create_run(
                thread_id=tid,
                user_id="live_user",
                input_data={"message": "hello live"},
                idempotency_key=f"idem_{tid}",
            )
            dup_run, _ = await qstore.create_run(
                thread_id=tid,
                user_id="live_user",
                input_data={"message": "duplicate"},
                idempotency_key=f"idem_{tid}",
            )
            self.assertEqual(run.run_id, dup_run.run_id)

            claimed = await qstore.claim_next_run(worker_id="live_w1", lease_ttl_s=5.0)
            assert claimed is not None
            self.assertEqual(claimed.run_id, run.run_id)
            self.assertGreaterEqual(claimed.fencing_token, 1)

            # Stale fencing token fails ownership validation
            with self.assertRaises(LeaseLostError):
                await qstore.finish_run(
                    run_id=claimed.run_id,
                    thread_id=tid,
                    worker_id="live_w1",
                    fencing_token=claimed.fencing_token - 1,
                    status="error",
                    error="stale",
                )

            # Redis Pub/Sub publish + Last-Event-ID replay
            ev1 = await broker.publish_event(run.run_id, "metadata", {"step": 1})
            ev2 = await broker.publish_event(run.run_id, "end", {"status": "success"})
            replayed = await broker.get_buffered_events(run.run_id, after_event_id=ev1.id)
            self.assertEqual([e.id for e in replayed], [ev2.id])

            done = await qstore.finish_run(
                run_id=claimed.run_id,
                thread_id=tid,
                worker_id="live_w1",
                fencing_token=claimed.fencing_token,
                status="success",
                result={"response": "ok"},
            )
            self.assertEqual(done.status, "success")
        finally:
            await qstore.delete_thread(tid)
            await broker.close()
            await pool.close()

    async def test_postgres_subtask_store_park_resume_and_live_sse_keepalive(self) -> None:
        settings = Settings(sse_keepalive_s=1.0)
        db_uri = settings.require_db_uri()
        assert settings.redis_url is not None, "REDIS_URL must be set for live server tests."

        pool = create_postgres_pool(db_uri, max_size=5)
        await pool.open(wait=True)
        qstore = PostgresQueueStore(pool)
        st_store = PostgresSubtaskStore(pool)
        broker = RedisPubSubBroker(settings.redis_url.get_secret_value(), resumable_ttl_s=60)
        tid = f"live_sub_{uuid.uuid4().hex[:10]}"

        try:
            await qstore.setup()
            await st_store.setup()

            parent, _ = await qstore.create_run(
                thread_id=tid,
                user_id="live_user",
                input_data={"message": "fan out"},
            )
            claimed = await qstore.claim_next_run(worker_id="live_w1", lease_ttl_s=15.0)
            assert claimed is not None and claimed.run_id == parent.run_id

            # Enqueue wave subtask + park parent
            batch = await st_store.enqueue_batch(
                parent_run_id=parent.run_id,
                parent_thread_id=tid,
                specs=[
                    SubtaskSpecInput(
                        agent_type="researcher",
                        batch_id="wave_live_1",
                        idempotency_key="live_child_1",
                        input={"description": "gather facts"},
                    )
                ],
            )
            self.assertEqual(len(batch), 1)
            parked = await qstore.park_run_for_subtasks(
                run_id=parent.run_id,
                thread_id=tid,
                worker_id="live_w1",
                fencing_token=claimed.fencing_token,
            )
            self.assertEqual(parked.status, "waiting_for_subtasks")

            # Claim and ack child subtask -> atomically requeue waiting parent
            child = await st_store.claim_next_subtask(worker_id="live_w2", lease_ttl_s=15.0)
            assert child is not None and child.task_id == batch[0].task_id
            await st_store.ack_subtask(
                task_id=child.task_id,
                worker_id="live_w2",
                fencing_token=child.fencing_token,
                result={"summary": "child ok", "delta": {}},
            )
            resumed = await st_store.try_resume_parent_if_all_terminal(
                parent_run_id=parent.run_id,
                command_builder=lambda sts: {"resume": {"count": len(sts)}},
                queue_store=qstore,
            )
            assert resumed is not None
            self.assertEqual(resumed.status, "pending")
            self.assertEqual(resumed.attempt, 0)

            # Live Redis non-cancelling SSE keepalive survival test
            runtime = AgentServerRuntime(
                settings=settings,
                queue_store=qstore,
                subtask_store=st_store,
                pubsub_broker=broker,
                enable_persistence=False,
                enable_mcp=False,
            )
            seen: list[dict[str, object]] = []

            async def _publish_later() -> None:
                await asyncio.sleep(1.4)
                await broker.publish_event(parent.run_id, "updates", {"ok": True})
                await broker.publish_event(parent.run_id, "end", {"status": "success"})

            pub = asyncio.create_task(_publish_later())
            async for frame in _sse_event_generator(
                _DummyRequest(),  # type: ignore[arg-type]
                runtime,
                run_id=parent.run_id,
                thread_id=tid,
            ):
                seen.append(frame)
            await pub
            self.assertTrue(any(f.get("comment") == "keepalive" for f in seen))
            self.assertTrue(any(f.get("event") == "updates" for f in seen))
            self.assertTrue(any(f.get("event") == "end" for f in seen))
        finally:
            await qstore.delete_thread(tid)
            await broker.close()
            await pool.close()


if __name__ == "__main__":
    unittest.main()
