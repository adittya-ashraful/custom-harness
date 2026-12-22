"""Unit tests for the Self-Healing Read-Only PostgreSQL SQL Sub-Agent."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic import ValidationError

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from harness.core.config import RunContext
from harness.core.settings import Settings
from harness.core.spawner import (
    AsyncTaskManager,
    execute_orchestrator_tool_calls,
    make_ingest_async_node,
)
from harness.filesystem.backend import MemoryVFSSession
from harness.subagents import (
    SQL_SUBAGENT_SPEC,
    SubAgentRegistry,
    build_sql_subagent,
    get_subagent_registry,
)
from harness.subagents.sql_agent import SQLAgentSettings, SQLGeneration, validate_sql
from harness.subagents.sql_agent.config import to_async_url
from harness.subagents.sql_agent.database import QueryExecutionResult
from harness.tools import ToolContext, ToolRegistry


class FakeSQLLLM(BaseChatModel):
    attempt: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-sql"

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        llm_self = self

        class _Structured:
            async def ainvoke(self, messages: list[BaseMessage], **kw: Any) -> SQLGeneration:
                llm_self.attempt += 1
                prompt = str(messages[-1].content)
                if "PostgreSQL Error:" not in prompt and llm_self.attempt == 1:
                    return SQLGeneration(
                        thought_process="Try querying wrong column first.",
                        sql_query="SELECT sum(wrong_col) FROM orders",
                    )
                if "Follow-up:" in prompt:
                    return SQLGeneration(
                        thought_process="Filter by APAC region.",
                        sql_query="SELECT count(*) AS cnt FROM orders WHERE region = 'APAC'",
                    )
                return SQLGeneration(
                    thought_process="Fix column name using schema.",
                    sql_query="SELECT sum(amount) AS total FROM orders",
                )

        return _Structured()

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
        prompt = str(messages[-1].content)
        if "APAC" in prompt:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="There are 12 orders in APAC."))]
            )
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="Total order revenue is 1500."))]
        )


class TestSQLSubAgent(unittest.IsolatedAsyncioTestCase):
    def test_sqlglot_readonly_validation_and_url_rewrite(self) -> None:
        self.assertIs(get_subagent_registry().get("sql_agent"), SQL_SUBAGENT_SPEC)
        self.assertEqual(
            to_async_url("postgresql://u:p@host:5432/db"),
            "postgresql+asyncpg://u:p@host:5432/db",
        )
        cfg = SQLAgentSettings(_env_file=None, db_url="postgres://u:p@host:5432/db")
        self.assertTrue(cfg.async_database_url.startswith("postgresql+asyncpg://"))
        self.assertEqual(cfg.database_url.get_secret_value(), "postgres://u:p@host:5432/db")

        legacy_cfg = SQLAgentSettings(_env_file=None, database_url="postgresql://u:p@host:5432/db")
        self.assertEqual(
            legacy_cfg.async_database_url,
            "postgresql+asyncpg://u:p@host:5432/db",
        )

        self.assertIsNone(validate_sql("SELECT count(*) FROM users"))
        self.assertIsNone(validate_sql("WITH cte AS (SELECT 1) SELECT * FROM cte"))
        self.assertIsNotNone(validate_sql("DROP TABLE users"))
        self.assertIsNotNone(validate_sql("SELECT pg_sleep(10)"))
        self.assertIsNotNone(validate_sql("SELECT 1; DELETE FROM users"))

    def test_sql_agent_loads_db_url_from_dotenv_and_ignores_harness_database_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_both = Path(tmpdir) / "both.env"
            env_both.write_text(
                "DATABASE_URL=postgresql://admin:pw@harness-host:5432/harness_db\n"
                "DB_URL=postgresql://sql_agent_ro:pw@ro-host:6543/analytics_db\n",
                encoding="utf-8",
            )
            env_only_harness = Path(tmpdir) / "harness_only.env"
            env_only_harness.write_text(
                "DATABASE_URL=postgresql://admin:pw@harness-host:5432/harness_db\n",
                encoding="utf-8",
            )

            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("DB_URL", "SQL_AGENT_DB_URL", "DATABASE_URL", "SUPABASE_DB_URI")
            }
            with patch.dict(os.environ, clean_env, clear=True):
                cfg = SQLAgentSettings(_env_file=env_both)
                self.assertEqual(
                    cfg.db_url.get_secret_value(),
                    "postgresql://sql_agent_ro:pw@ro-host:6543/analytics_db",
                )
                self.assertEqual(
                    cfg.async_database_url,
                    "postgresql+asyncpg://sql_agent_ro:pw@ro-host:6543/analytics_db",
                )

                # Must NOT silently fall back to the Harness's read-write DATABASE_URL
                with self.assertRaises(ValidationError):
                    SQLAgentSettings(_env_file=env_only_harness)

                # Invalid URL scheme must fail validation immediately
                with self.assertRaises(ValidationError):
                    SQLAgentSettings(_env_file=None, db_url="mysql://u:p@host:3306/db")

    async def test_sql_agent_self_healing_and_async_followup(self) -> None:
        fake_engine = MagicMock()
        schema_mock = AsyncMock(
            return_value="Schema: public\nTable orders:\n  - id (integer, PK)\n  - amount (numeric)\n  - region (text)"
        )

        async def fake_exec_query(sql: str, engine: Any, **kw: Any) -> QueryExecutionResult:
            err = validate_sql(sql)
            if err:
                return QueryExecutionResult(status="error", data=None, error=err)
            if "wrong_col" in sql:
                return QueryExecutionResult(
                    status="error",
                    data=None,
                    error='column "wrong_col" does not exist',
                )
            if "APAC" in sql:
                return QueryExecutionResult(status="success", data=[{"cnt": 12}], error=None)
            return QueryExecutionResult(status="success", data=[{"total": 1500.0}], error=None)

        with (
            patch("harness.subagents.sql_agent.agent.nodes.fetch_db_schema", side_effect=schema_mock),
            patch("harness.subagents.sql_agent.agent.nodes.execute_safe_query", side_effect=fake_exec_query),
        ):
            fake_llm = FakeSQLLLM()
            sql_spec = build_sql_subagent(
                llm=fake_llm,
                engine=fake_engine,
                max_attempts=3,
                row_limit=50,
                statement_timeout_ms=5000,
            )
            t_reg = ToolRegistry(include_delegation=True)
            s_reg = SubAgentRegistry(tool_registry=t_reg)
            s_reg.register(sql_spec)

            cfg = Settings(_env_file=None, memory_backend="memory", memory_embedding_model=None)
            manager = AsyncTaskManager(settings=cfg, subagent_registry=s_reg)
            sess = MemoryVFSSession({}, writer="orchestrator")
            ctx = ToolContext(
                run_ctx=RunContext("thread_sql_e2e", "u1"),
                state_files={},
                settings=cfg,
                subagent_registry=s_reg,
                task_manager=manager,
            )

            # Sync self-healing retry (attempt 1 fails, attempt 2 succeeds)
            msgs, _ = await execute_orchestrator_tool_calls(
                [
                    {
                        "id": "sql_sync_1",
                        "name": "task",
                        "args": {"subagent_type": "sql_agent", "description": "What is total revenue?"},
                    }
                ],
                sess,
                registry=t_reg,
                ctx=ctx,
            )
            self.assertIn("Total order revenue is 1500.", msgs[0].content)
            self.assertIn("SELECT sum(amount) AS total FROM orders", msgs[0].content)
            self.assertEqual(fake_llm.attempt, 2)

            # Async run + follow-up reuses cached db_schema
            start_msgs, _ = await execute_orchestrator_tool_calls(
                [
                    {
                        "id": "sql_async_1",
                        "name": "start_async_task",
                        "args": {"subagent_type": "sql_agent", "description": "Total revenue?"},
                    }
                ],
                sess,
                registry=t_reg,
                ctx=ctx,
            )
            tid = json.loads(start_msgs[0].content)["task_id"]
            await asyncio.sleep(0.1)
            rec1, _, _ = await manager.check(tid)
            self.assertEqual(rec1["status"], "success")
            schema_calls_before = schema_mock.await_count

            await manager.update(tid, "Now count orders in APAC")
            await asyncio.sleep(0.1)
            ingest = make_ingest_async_node(task_manager=manager)
            ing = await ingest(
                {"files": {}},
                config={"configurable": {"thread_id": "thread_sql_e2e", "user_id": "u1"}},
            )
            self.assertEqual(len(ing["messages"]), 1)
            self.assertIn("12 orders in APAC", ing["messages"][0].content)
            self.assertEqual(schema_mock.await_count, schema_calls_before)

            await manager.shutdown()


if __name__ == "__main__":
    unittest.main()
