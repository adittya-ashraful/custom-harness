"""LangGraph StateGraph wiring and provider-agnostic LLM factory for the SQL sub-agent."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from harness.subagents.sql_agent.agent.nodes import (
    make_execute_sql_node,
    make_fetch_schema_node,
    make_generate_sql_node,
    make_give_up_node,
    make_summarize_node,
)
from harness.subagents.sql_agent.config import SQLAgentSettings, get_sql_settings
from harness.subagents.sql_agent.database import create_db_engine, get_shared_db_engine
from harness.subagents.sql_agent.schemas import AgentState

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

RouteTarget = Literal["summarize", "give_up", "generate_sql"]


def build_chat_model(settings: SQLAgentSettings | None = None) -> BaseChatModel:
    """Instantiate a provider-agnostic LangChain chat model from `SQLAgentSettings`."""
    cfg = settings or get_sql_settings()
    provider, model_name = cfg.resolved_provider_and_model
    kwargs: dict[str, Any] = {
        "timeout": cfg.llm_timeout_s,
    }
    if cfg.llm_temperature is not None:
        kwargs["temperature"] = cfg.llm_temperature
    api_key = cfg.resolved_api_key
    if api_key:
        kwargs["api_key"] = api_key
    if cfg.llm_base_url:
        kwargs["base_url"] = cfg.llm_base_url

    return init_chat_model(
        model_name,
        model_provider=provider,
        **kwargs,
    )


def make_post_execution_router(max_attempts: int = 3):
    """Build the conditional-edge router that runs after `execute_sql`."""

    def route_after_execution(state: AgentState) -> RouteTarget:
        """Route to `summarize` on success, `give_up` at max attempts, else retry."""
        error = state.get("execution_error")
        if not error:
            return "summarize"
        iterations = int(state.get("iterations") or 0)
        if iterations >= max_attempts:
            return "give_up"
        return "generate_sql"

    return route_after_execution


def build_graph(
    llm: BaseChatModel | None = None,
    engine: AsyncEngine | None = None,
    *,
    settings: SQLAgentSettings | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    max_attempts: int | None = None,
    row_limit: int | None = None,
    statement_timeout_ms: int | None = None,
) -> CompiledStateGraph:
    """Compile and return the Self-Healing SQL Sub-Agent `StateGraph`."""
    needs_settings = (
        settings is not None
        or llm is None
        or engine is None
        or max_attempts is None
        or row_limit is None
        or statement_timeout_ms is None
    )
    cfg = settings if settings is not None else (get_sql_settings() if needs_settings else None)

    resolved_llm = llm if llm is not None else build_chat_model(cfg)
    db_engine = (
        engine
        if engine is not None
        else (create_db_engine(settings) if settings is not None else get_shared_db_engine())
    )
    effective_max_attempts = (
        max_attempts if max_attempts is not None else (cfg.max_attempts if cfg else 3)
    )
    effective_row_limit = row_limit if row_limit is not None else (cfg.row_limit if cfg else 50)
    effective_timeout_ms = (
        statement_timeout_ms
        if statement_timeout_ms is not None
        else (cfg.statement_timeout_ms if cfg else 5000)
    )

    effective_schemas = cfg.schema_list if cfg else ("public",)

    builder = StateGraph(AgentState)
    builder.add_node(
        "fetch_schema",
        make_fetch_schema_node(
            db_engine,
            schemas=effective_schemas,
            statement_timeout_ms=effective_timeout_ms,
        ),
    )
    builder.add_node("generate_sql", make_generate_sql_node(resolved_llm))
    builder.add_node(
        "execute_sql",
        make_execute_sql_node(
            db_engine,
            row_limit=effective_row_limit,
            statement_timeout_ms=effective_timeout_ms,
        ),
    )
    builder.add_node("summarize", make_summarize_node(resolved_llm))
    builder.add_node("give_up", make_give_up_node())

    builder.add_edge(START, "fetch_schema")
    builder.add_edge("fetch_schema", "generate_sql")
    builder.add_edge("generate_sql", "execute_sql")
    builder.add_conditional_edges(
        "execute_sql",
        make_post_execution_router(effective_max_attempts),
        {
            "summarize": "summarize",
            "give_up": "give_up",
            "generate_sql": "generate_sql",
        },
    )
    builder.add_edge("summarize", END)
    builder.add_edge("give_up", END)

    return builder.compile(checkpointer=checkpointer)


build_sql_graph = build_graph
