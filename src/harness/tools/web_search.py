"""Optional Tavily web search tool for the `researcher` sub-agent and orchestrator."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from harness.filesystem.base import VFSSession
from harness.tools.registry import ToolContext


class WebSearchInput(BaseModel):
    """Input schema for Tavily web search."""

    query: str = Field(
        min_length=1,
        max_length=500,
        description="Search query to look up current information on the web.",
    )
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of search results to return (1-10).",
    )
    search_depth: Literal["basic", "advanced"] = Field(
        default="basic",
        description="Tavily search depth: 'basic' (fast) or 'advanced' (deeper extraction).",
    )
    topic: Literal["general", "news", "finance"] = Field(
        default="general",
        description="Search topic vertical ('general', 'news', or 'finance').",
    )
    include_answer: bool = Field(
        default=True,
        description="Whether to include a concise synthesized answer from Tavily.",
    )


@tool("web_search", args_schema=WebSearchInput)
def web_search_tool(
    query: str,
    max_results: int = 5,
    search_depth: Literal["basic", "advanced"] = "basic",
    topic: Literal["general", "news", "finance"] = "general",
    include_answer: bool = True,
) -> str:
    """Search the web via Tavily for up-to-date external information, documentation, and news."""
    del max_results, search_depth, topic, include_answer
    return query


def _resolve_tavily_api_key(ctx: ToolContext | None) -> str | None:
    if ctx is not None and ctx.settings is not None:
        key_secret = getattr(ctx.settings, "tavily_api_key", None)
        if key_secret is not None:
            val = key_secret.get_secret_value().strip()
            if val:
                return val
    env_val = (os.environ.get("TAVILY_API_KEY") or "").strip()
    return env_val or None


async def execute_web_search(
    args: dict[str, Any],
    session: VFSSession,
    ctx: ToolContext,
) -> str:
    """Execute a web search using Tavily when `TAVILY_API_KEY` is configured."""
    del session
    query = str(args.get("query") or "").strip()
    if not query:
        raise ValueError("web_search requires a non-empty `query`.")

    api_key = _resolve_tavily_api_key(ctx)
    if not api_key:
        return json.dumps(
            {
                "status": "unavailable",
                "error": (
                    "Tavily web search is not configured. Set TAVILY_API_KEY in .env "
                    "to enable live web search."
                ),
                "results": [],
            }
        )

    max_results = max(1, min(10, int(args.get("max_results", 5))))
    search_depth = str(args.get("search_depth") or "basic")
    topic = str(args.get("topic") or "general")
    raw_inc = args.get("include_answer", True)
    include_answer = (
        raw_inc.strip().lower() not in ("false", "0", "no", "off", "")
        if isinstance(raw_inc, str)
        else bool(raw_inc)
    )

    try:
        from tavily import AsyncTavilyClient

        client = AsyncTavilyClient(api_key=api_key)
        raw = await client.search(
            query=query,
            max_results=max_results,
            search_depth=search_depth,
            topic=topic,
            include_answer=include_answer,
        )
    except ImportError:
        from tavily import TavilyClient

        sync_client = TavilyClient(api_key=api_key)
        raw = await asyncio.to_thread(
            sync_client.search,
            query=query,
            max_results=max_results,
            search_depth=search_depth,
            topic=topic,
            include_answer=include_answer,
        )

    results_out: list[dict[str, Any]] = []
    for item in (raw.get("results") or [])[:max_results]:
        if not isinstance(item, dict):
            continue
        snippet = str(item.get("content") or "").strip()
        if len(snippet) > 1200:
            snippet = snippet[:1200] + "..."
        results_out.append(
            {
                "title": str(item.get("title") or ""),
                "url": str(item.get("url") or ""),
                "content": snippet,
                "score": item.get("score"),
            }
        )

    payload: dict[str, Any] = {
        "query": query,
        "answer": raw.get("answer") if include_answer else None,
        "results": results_out,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def get_web_search_tools() -> list[BaseTool]:
    """Return the Tavily web search tool list."""
    return [web_search_tool]
