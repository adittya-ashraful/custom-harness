"""Self-Healing Read-Only PostgreSQL SQL Sub-Agent integration for the Harness."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph

from harness.state import SubTask
from harness.subagents.registry import CompiledSubAgentSpec
from harness.subagents.sql_agent.agent.graph import build_chat_model, build_graph, build_sql_graph
from harness.subagents.sql_agent.config import SQLAgentSettings, get_sql_settings
from harness.subagents.sql_agent.database import (
    create_db_engine,
    dispose_shared_db_engine,
    execute_safe_query,
    fetch_db_schema,
    get_shared_db_engine,
    validate_sql,
)
from harness.subagents.sql_agent.schemas import (
    AgentState,
    SQLAgentState,
    SQLGeneration,
    make_initial_state,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

SQL_SUBAGENT_DESCRIPTION = (
    "Inspect live PostgreSQL database schemas, generate and self-heal read-only SELECT SQL "
    "queries, execute them safely with statement timeouts, and return concise data answers."
)


class LazySQLSubAgentRunnable:
    """Lazily builds and caches the compiled SQL StateGraph on first invocation.

    Prevents import-time crashes or premature DB pool creation when `DB_URL`
    or LLM credentials are not configured yet (e.g. during unit tests).
    """

    def __init__(
        self,
        *,
        settings: SQLAgentSettings | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        max_attempts: int | None = None,
        row_limit: int | None = None,
        statement_timeout_ms: int | None = None,
    ) -> None:
        self._settings = settings
        self._explicit_checkpointer = checkpointer is not None
        self._checkpointer: BaseCheckpointSaver | None = checkpointer
        self._max_attempts = max_attempts
        self._row_limit = row_limit
        self._statement_timeout_ms = statement_timeout_ms
        self._compiled: CompiledStateGraph | None = None

    @property
    def checkpointer(self) -> BaseCheckpointSaver:
        if self._checkpointer is None:
            self._checkpointer = MemorySaver()
        return self._checkpointer

    def bind_checkpointer(self, checkpointer: BaseCheckpointSaver) -> None:
        """Inject the shared checkpointer (e.g. `AsyncPostgresSaver`) instead of a private `MemorySaver`."""
        if not self._explicit_checkpointer and self._checkpointer is not checkpointer:
            self._checkpointer = checkpointer
            self._compiled = None

    def _get_graph(self) -> CompiledStateGraph:
        if self._compiled is None:
            self._compiled = build_graph(
                settings=self._settings,
                checkpointer=self.checkpointer,
                max_attempts=self._max_attempts,
                row_limit=self._row_limit,
                statement_timeout_ms=self._statement_timeout_ms,
            )
        return self._compiled

    async def ainvoke(
        self,
        input_data: dict[str, Any],
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await self._get_graph().ainvoke(input_data, config=config)

    async def astream(
        self,
        input_data: dict[str, Any],
        config: dict[str, Any] | None = None,
        *,
        stream_mode: str = "updates",
    ) -> AsyncIterator[Any]:
        async for chunk in self._get_graph().astream(
            input_data,
            config=config,
            stream_mode=stream_mode,
        ):
            yield chunk

    async def aget_state(self, config: dict[str, Any]) -> Any:
        return await self._get_graph().aget_state(config)


def _map_subtask_to_sql_state(task: SubTask) -> dict[str, Any]:
    return dict(make_initial_state(task["description"]))


def _map_followup_to_sql_state(message: str, prior: dict[str, Any]) -> dict[str, Any]:
    prior_q = str(prior.get("question") or "").strip()
    combined_q = f"{prior_q}\nFollow-up: {message}".strip() if prior_q else message.strip()
    return {
        "messages": [HumanMessage(content=message.strip())],
        "question": combined_q,
        "generated_sql": "",
        "thought_process": "",
        "execution_error": None,
        "query_result": None,
        "iterations": 0,
        "final_answer": "",
    }


def _map_sql_output(final_state: dict[str, Any]) -> str:
    answer = str(final_state.get("final_answer") or "").strip()
    sql = str(final_state.get("generated_sql") or "").strip()
    if answer and sql and sql not in answer:
        return f"{answer}\n\nExecuted SQL:\n```sql\n{sql}\n```"
    return answer


def build_sql_subagent(
    *,
    name: str = "sql_agent",
    description: str = SQL_SUBAGENT_DESCRIPTION,
    llm: BaseChatModel | None = None,
    engine: AsyncEngine | None = None,
    settings: SQLAgentSettings | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    max_attempts: int | None = None,
    row_limit: int | None = None,
    statement_timeout_ms: int | None = None,
    async_enabled: bool = True,
    update_strategy: Literal["interrupt", "enqueue"] | None = None,
) -> CompiledSubAgentSpec:
    """Build a `CompiledSubAgentSpec` wrapping the Self-Healing SQL Sub-Agent."""
    if llm is not None or engine is not None:
        saver = checkpointer if checkpointer is not None else MemorySaver()
        runnable: Any = build_graph(
            llm=llm,
            engine=engine,
            settings=settings,
            checkpointer=saver,
            max_attempts=max_attempts,
            row_limit=row_limit,
            statement_timeout_ms=statement_timeout_ms,
        )
    else:
        runnable = LazySQLSubAgentRunnable(
            settings=settings,
            checkpointer=checkpointer,
            max_attempts=max_attempts,
            row_limit=row_limit,
            statement_timeout_ms=statement_timeout_ms,
        )

    return CompiledSubAgentSpec(
        name=name,
        description=description,
        runnable=runnable,
        async_enabled=async_enabled,
        update_strategy=update_strategy,
        input_mapper=_map_subtask_to_sql_state,
        followup_mapper=_map_followup_to_sql_state,
        output_mapper=_map_sql_output,
    )


SQL_SUBAGENT_SPEC: CompiledSubAgentSpec = build_sql_subagent()

__all__ = [
    "AgentState",
    "LazySQLSubAgentRunnable",
    "SQLAgentSettings",
    "SQLAgentState",
    "SQLGeneration",
    "SQL_SUBAGENT_DESCRIPTION",
    "SQL_SUBAGENT_SPEC",
    "build_chat_model",
    "build_graph",
    "build_sql_graph",
    "build_sql_subagent",
    "create_db_engine",
    "dispose_shared_db_engine",
    "execute_safe_query",
    "fetch_db_schema",
    "get_shared_db_engine",
    "get_sql_settings",
    "make_initial_state",
    "validate_sql",
]
