"""SQL sub-agent state definition and LLM structured output schema."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class AgentState(TypedDict, total=False):
    """Shared state passed between SQL sub-agent LangGraph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    db_schema: str
    generated_sql: str
    thought_process: str
    execution_error: str | None
    query_result: list[dict[str, Any]] | None
    iterations: int
    final_answer: str
    status: str | None


SQLAgentState = AgentState


def make_initial_state(question: str) -> AgentState:
    """Create a fully populated initial :class:`AgentState` for a SQL sub-agent run."""
    clean_question = question.strip()
    return {
        "messages": [HumanMessage(content=clean_question)],
        "question": clean_question,
        "db_schema": "",
        "generated_sql": "",
        "thought_process": "",
        "execution_error": None,
        "query_result": None,
        "iterations": 0,
        "final_answer": "",
    }


class SQLGeneration(BaseModel):
    """Structured output schema returned by the SQL generation LLM call."""

    thought_process: str = Field(
        description=(
            "Step-by-step reasoning explaining why this SQL query answers the question "
            "using the provided schema, or how the previous PostgreSQL error was diagnosed and fixed."
        ),
    )
    sql_query: str = Field(
        description=(
            "A single valid, read-only PostgreSQL SELECT (or WITH ... SELECT) statement "
            "using only tables and columns present in the provided schema."
        ),
    )
