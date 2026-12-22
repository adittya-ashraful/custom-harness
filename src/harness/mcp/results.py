"""Multimodal MCP 2.0 result conversion with size and model-capability safety guards."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages.content import (
    create_file_block,
    create_image_block,
    create_text_block,
)
from mcp.types import (
    AudioContent,
    BlobResourceContents,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
)

ToolContent = str | list[dict[str, Any]]


@dataclass(slots=True)
class ConvertedMCPResult:
    """Normalized LangChain representation of an MCP 2.0 `CallToolResult`."""

    content: ToolContent
    artifact: dict[str, Any] | None
    status: Literal["success", "error"]
    text_summary: str
    has_multimodal: bool


def _estimate_base64_bytes(b64_data: str) -> int:
    """Estimate decoded byte size of a base64 string without allocating decoded bytes."""
    cleaned = b64_data.strip()
    if not cleaned:
        return 0
    padding = cleaned.count("=", max(0, len(cleaned) - 2))
    return max(0, (len(cleaned) * 3) // 4 - padding)


def _make_audio_block(b64_data: str, mime_type: str) -> dict[str, Any]:
    """Build a standard LangChain audio content block."""
    return {
        "type": "audio",
        "base64": b64_data,
        "mime_type": mime_type,
    }


def _convert_single_block(
    block: Any,
    *,
    multimodal_enabled: bool,
    max_inline_bytes: int,
) -> tuple[dict[str, Any], bool]:
    """Convert one MCP 2.0 content block into `(langchain_block, is_multimodal)`."""
    if isinstance(block, TextContent):
        return dict(create_text_block(text=block.text)), False

    if isinstance(block, ImageContent):
        mime = block.mime_type or "image/png"
        size_bytes = _estimate_base64_bytes(block.data)
        if not multimodal_enabled:
            return (
                dict(
                    create_text_block(
                        text=f"[MCP image omitted: multimodal disabled; mime_type={mime}, approx_bytes={size_bytes}]"
                    )
                ),
                False,
            )
        if size_bytes > max_inline_bytes:
            return (
                dict(
                    create_text_block(
                        text=(
                            f"[MCP image exceeded inline limit ({size_bytes} > {max_inline_bytes} bytes); "
                            f"mime_type={mime}]"
                        )
                    )
                ),
                False,
            )
        return dict(create_image_block(base64=block.data, mime_type=mime)), True

    if isinstance(block, AudioContent):
        mime = block.mime_type or "audio/mpeg"
        size_bytes = _estimate_base64_bytes(block.data)
        if not multimodal_enabled:
            return (
                dict(
                    create_text_block(
                        text=f"[MCP audio omitted: multimodal disabled; mime_type={mime}, approx_bytes={size_bytes}]"
                    )
                ),
                False,
            )
        if size_bytes > max_inline_bytes:
            return (
                dict(
                    create_text_block(
                        text=(
                            f"[MCP audio exceeded inline limit ({size_bytes} > {max_inline_bytes} bytes); "
                            f"mime_type={mime}]"
                        )
                    )
                ),
                False,
            )
        return _make_audio_block(block.data, mime), True

    if isinstance(block, ResourceLink):
        uri = str(block.uri)
        mime = block.mime_type or None
        if not multimodal_enabled:
            return (
                dict(
                    create_text_block(
                        text=f"[MCP resource link: uri={uri}, mime_type={mime or 'unknown'}]"
                    )
                ),
                False,
            )
        if mime and mime.startswith("image/"):
            return dict(create_image_block(url=uri, mime_type=mime)), True
        return dict(create_file_block(url=uri, mime_type=mime)), True

    if isinstance(block, EmbeddedResource):
        resource = block.resource
        if isinstance(resource, TextResourceContents):
            return dict(create_text_block(text=resource.text)), False
        if isinstance(resource, BlobResourceContents):
            mime = resource.mime_type or "application/octet-stream"
            size_bytes = _estimate_base64_bytes(resource.blob)
            if not multimodal_enabled or size_bytes > max_inline_bytes:
                reason = (
                    "multimodal disabled"
                    if not multimodal_enabled
                    else f"exceeded inline limit ({size_bytes} > {max_inline_bytes} bytes)"
                )
                return (
                    dict(
                        create_text_block(
                            text=f"[MCP embedded blob omitted: {reason}; uri={resource.uri}, mime_type={mime}]"
                        )
                    ),
                    False,
                )
            if mime.startswith("image/"):
                return dict(create_image_block(base64=resource.blob, mime_type=mime)), True
            return dict(create_file_block(base64=resource.blob, mime_type=mime)), True

    # Dict-shaped fallback (e.g. already-normalized blocks or mock results)
    if isinstance(block, dict):
        btype = str(block.get("type") or "")
        if btype == "text":
            return dict(create_text_block(text=str(block.get("text") or ""))), False
        if btype in ("image", "file", "audio") and multimodal_enabled:
            return dict(block), True
        return dict(create_text_block(text=str(block))), False

    return dict(create_text_block(text=str(block))), False


def summarize_tool_content(content: ToolContent) -> str:
    """Return a concise text summary of string or multimodal content blocks."""
    if isinstance(content, str):
        return content
    text_parts: list[str] = []
    non_text_counts: dict[str, int] = {}
    for block in content:
        btype = str(block.get("type") or "unknown")
        if btype == "text":
            txt = str(block.get("text") or "").strip()
            if txt:
                text_parts.append(txt)
        else:
            non_text_counts[btype] = non_text_counts.get(btype, 0) + 1
    if non_text_counts:
        summary = ", ".join(f"{cnt} {kind}" for kind, cnt in sorted(non_text_counts.items()))
        text_parts.append(f"[multimodal blocks: {summary}]")
    return "\n".join(text_parts).strip()


def convert_mcp_call_result(
    result: Any,
    *,
    multimodal_enabled: bool = True,
    max_inline_bytes: int = 2 * 1024 * 1024,
) -> ConvertedMCPResult:
    """Convert an MCP 2.0 `CallToolResult` into LangChain content, artifact, and status.

    - Plain-text-only results collapse cleanly into a `str` so existing text-centric
      code paths remain unchanged.
    - Results containing images, files, or audio return standard LangChain content
      blocks (`list[dict[str, Any]]`) ready for multimodal `ToolMessage` delivery.
    - `structured_content` is preserved in `artifact={"structured_content": ...}`.
    - `is_error=True` maps to `status="error"` carrying the server's error payload.
    """
    raw_blocks = getattr(result, "content", None) or []
    is_error = bool(getattr(result, "is_error", False))
    structured = getattr(result, "structured_content", None)

    converted_blocks: list[dict[str, Any]] = []
    has_multimodal = False

    for raw in raw_blocks:
        block, is_mm = _convert_single_block(
            raw,
            multimodal_enabled=multimodal_enabled,
            max_inline_bytes=max_inline_bytes,
        )
        converted_blocks.append(block)
        if is_mm:
            has_multimodal = True

    if not converted_blocks:
        if is_error:
            content: ToolContent = (
                json.dumps(structured, indent=2, default=str)
                if structured is not None
                else "The MCP tool reported an error with empty content."
            )
        elif structured is not None:
            content = json.dumps(structured, indent=2, default=str)
        else:
            content = ""
    elif not has_multimodal:
        content = "\n".join(str(b.get("text") or "") for b in converted_blocks)
    else:
        content = converted_blocks

    artifact = {"structured_content": structured} if structured is not None else None
    status: Literal["success", "error"] = "error" if is_error else "success"
    summary = summarize_tool_content(content)

    return ConvertedMCPResult(
        content=content,
        artifact=artifact,
        status=status,
        text_summary=summary,
        has_multimodal=has_multimodal,
    )


def decode_base64_preview(b64_data: str, max_bytes: int = 32) -> bytes:
    """Decode up to `max_bytes` from a base64 payload for validation or tests."""
    return base64.b64decode(b64_data)[:max_bytes]
