"""Static discovery-time MCP tool filtering and runtime query-aware tool selection."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any

from harness.mcp.config import MCPToolFilterConfig

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _extract_annotations(tool: Any) -> dict[str, Any]:
    """Read MCP tool annotations safely from either an `mcp.types.Tool` or `BaseTool`."""
    ann = getattr(tool, "annotations", None)
    if ann is not None:
        if hasattr(ann, "model_dump"):
            return dict(ann.model_dump(exclude_none=True))
        if isinstance(ann, Mapping):
            return dict(ann)
    meta = getattr(tool, "metadata", None)
    if isinstance(meta, Mapping):
        mcp_meta = meta.get("mcp")
        if isinstance(mcp_meta, Mapping):
            tool_meta = mcp_meta.get("tool")
            if isinstance(tool_meta, Mapping) and isinstance(tool_meta.get("annotations"), Mapping):
                return dict(tool_meta["annotations"])
    return {}


def apply_static_tool_filter(
    tools: Sequence[Any],
    filter_cfg: MCPToolFilterConfig,
) -> list[Any]:
    """Filter discovered MCP tools according to server-level `MCPToolFilterConfig`."""
    filtered: list[Any] = []
    for tool in tools:
        name = str(getattr(tool, "name", ""))
        if not name:
            continue

        if filter_cfg.exclude_tools and any(
            fnmatchcase(name, pat) for pat in filter_cfg.exclude_tools
        ):
            continue

        if filter_cfg.include_tools and not any(
            fnmatchcase(name, pat) for pat in filter_cfg.include_tools
        ):
            continue

        annotations = _extract_annotations(tool)
        if filter_cfg.read_only_only and not bool(annotations.get("read_only_hint", False)):
            continue
        if filter_cfg.exclude_destructive and bool(annotations.get("destructive_hint", False)):
            continue

        filtered.append(tool)
        if filter_cfg.max_tools is not None and len(filtered) >= filter_cfg.max_tools:
            break

    return filtered


@dataclass(frozen=True, slots=True)
class ToolCandidate:
    """Lightweight descriptor of a registered MCP tool for runtime selection."""

    name: str
    description: str
    server_name: str = ""
    tags: tuple[str, ...] = ()
    pinned: bool = False


class ToolSelector:
    """Query-aware runtime selector that caps MCP tools injected per turn to avoid context bloat.

    Uses fast BM25-inspired lexical scoring over tool name, server name, description,
    and tags, with optional cosine-similarity boost when a LangChain embeddings model
    is provided.
    """

    def __init__(
        self,
        *,
        max_tools: int | None = 24,
        embeddings: Any | None = None,
    ) -> None:
        self._max_tools = max_tools
        self._embeddings = embeddings
        self._embed_cache: dict[str, list[float]] = {}

    @property
    def max_tools(self) -> int | None:
        return self._max_tools

    def select(
        self,
        candidates: Sequence[ToolCandidate],
        *,
        query: str | None = None,
        limit: int | None = None,
        pinned_names: Iterable[str] = (),
    ) -> list[str]:
        """Select up to `limit` MCP tool names ranked by relevance to `query`."""
        cap = limit if limit is not None else self._max_tools
        if cap is None or len(candidates) <= cap:
            return [c.name for c in candidates]

        pinned_set = set(pinned_names)
        pinned: list[ToolCandidate] = []
        rankable: list[ToolCandidate] = []
        for cand in candidates:
            if cand.pinned or cand.name in pinned_set:
                pinned.append(cand)
            else:
                rankable.append(cand)

        remaining_slots = max(0, cap - len(pinned))
        if remaining_slots == 0:
            return [c.name for c in pinned[:cap]]

        q_tokens = _tokenize(query or "")
        if not q_tokens:
            selected = [*pinned, *rankable[:remaining_slots]]
            return [c.name for c in selected]

        # Build inverse document frequency across rankable candidates
        docs: list[tuple[ToolCandidate, list[str], list[str]]] = []
        df: dict[str, int] = {}
        for cand in rankable:
            name_tokens = _tokenize(f"{cand.name} {cand.server_name} {' '.join(cand.tags)}")
            desc_tokens = _tokenize(cand.description)
            unique_tokens = set(name_tokens) | set(desc_tokens)
            for tok in unique_tokens:
                df[tok] = df.get(tok, 0) + 1
            docs.append((cand, name_tokens, desc_tokens))

        num_docs = max(1, len(docs))
        scored: list[tuple[float, int, ToolCandidate]] = []
        for idx, (cand, name_tokens, desc_tokens) in enumerate(docs):
            name_set = set(name_tokens)
            desc_set = set(desc_tokens)
            score = 0.0
            for qt in q_tokens:
                idf = math.log((num_docs + 1.0) / (df.get(qt, 0) + 1.0)) + 1.0
                if qt in name_set:
                    score += 3.0 * idf
                elif any(nt.startswith(qt) or qt.startswith(nt) for nt in name_set if len(nt) >= 3):
                    score += 1.5 * idf
                if qt in desc_set:
                    score += 1.0 * idf
            scored.append((score, -idx, cand))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen = [*pinned, *(item[2] for item in scored[:remaining_slots])]
        return [c.name for c in chosen]

    async def aselect(
        self,
        candidates: Sequence[ToolCandidate],
        *,
        query: str | None = None,
        limit: int | None = None,
        pinned_names: Iterable[str] = (),
    ) -> list[str]:
        """Async selection with optional semantic embedding rerank when `embeddings` is set."""
        cap = limit if limit is not None else self._max_tools
        if cap is None or len(candidates) <= cap or not query or self._embeddings is None:
            return self.select(candidates, query=query, limit=limit, pinned_names=pinned_names)

        # Compute lexical scores first, then blend cosine similarity when available.
        lexical_order = self.select(
            candidates, query=query, limit=len(candidates), pinned_names=pinned_names
        )
        lexical_rank = {name: i for i, name in enumerate(lexical_order)}
        pinned_set = set(pinned_names)
        pinned = [c for c in candidates if c.pinned or c.name in pinned_set]
        rankable = [c for c in candidates if c not in pinned]
        remaining_slots = max(0, cap - len(pinned))
        if remaining_slots == 0:
            return [c.name for c in pinned[:cap]]

        try:
            q_vec = await self._embed_text(query)
            scored: list[tuple[float, ToolCandidate]] = []
            total = max(1, len(rankable))
            for cand in rankable:
                text = f"{cand.server_name} {cand.name}: {cand.description} {' '.join(cand.tags)}"
                c_vec = await self._embed_text(text)
                cos = _cosine_similarity(q_vec, c_vec)
                lex_bonus = 1.0 - (lexical_rank.get(cand.name, total) / total)
                scored.append((0.7 * cos + 0.3 * lex_bonus, cand))
            scored.sort(key=lambda item: item[0], reverse=True)
            chosen = [*pinned, *(item[1] for item in scored[:remaining_slots])]
            return [c.name for c in chosen]
        except Exception:
            return self.select(candidates, query=query, limit=limit, pinned_names=pinned_names)

    async def _embed_text(self, text: str) -> list[float]:
        cached = self._embed_cache.get(text)
        if cached is not None:
            return cached
        if hasattr(self._embeddings, "aembed_query"):
            vec = list(await self._embeddings.aembed_query(text))
        else:
            vec = list(self._embeddings.embed_query(text))
        self._embed_cache[text] = vec
        return vec


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)
