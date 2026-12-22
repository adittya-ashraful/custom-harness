"""VFS tool schemas and execution helpers (`ls`, `read_file`, `write_file`, `edit_file`, `delete_file`, `glob`, `grep`)."""

from __future__ import annotations

import json
from typing import Any, Literal

from langchain.tools import BaseTool, tool
from pydantic import BaseModel, Field

from harness.filesystem.base import VFSSession


class LsInput(BaseModel):
    path: str = Field(
        default="/",
        description="Virtual directory path to list (defaults to '/').",
    )
    details: bool = Field(
        default=False,
        description="If True, include file sizes, timestamps, writers, and virtual subdirectories.",
    )


class ReadFileInput(BaseModel):
    path: str = Field(description="Virtual file path to read (e.g. '/todo.md').")
    offset: int = Field(
        default=0,
        ge=0,
        description="Zero-based starting line index for paginated reading.",
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        le=5000,
        description="Optional maximum number of lines to return.",
    )
    line_numbers: bool = Field(
        default=False,
        description="If True, format output with 1-based line numbers (`cat -n` style).",
    )


class WriteFileInput(BaseModel):
    path: str = Field(description="Virtual file path to create or overwrite.")
    content: str = Field(description="Full UTF-8 text content to write to the file.")


class EditFileInput(BaseModel):
    path: str = Field(description="Virtual file path to edit.")
    old_text: str = Field(description="Exact existing substring to replace.")
    new_text: str = Field(description="Replacement text.")
    replace_all: bool = Field(
        default=False,
        description="If True, replace every occurrence of old_text in the file.",
    )


class DeleteFileInput(BaseModel):
    path: str = Field(description="Virtual file or directory path to delete.")
    recursive: bool = Field(
        default=False,
        description="If True, recursively delete all live files under a virtual directory path.",
    )


class GlobInput(BaseModel):
    pattern: str = Field(
        min_length=1,
        description="POSIX glob pattern (supports `**`, e.g. '**/*.py' or '/work/**/*.md').",
    )
    path: str = Field(
        default="/",
        description="Base virtual directory to search within (defaults to '/').",
    )


class GrepInput(BaseModel):
    pattern: str = Field(
        min_length=1,
        description="Regular expression or literal string to search for in VFS files.",
    )
    path: str = Field(
        default="/",
        description="Base virtual directory to search within (defaults to '/').",
    )
    glob: str | None = Field(
        default=None,
        description="Optional glob filter limiting which files are searched (e.g. '**/*.md').",
    )
    ignore_case: bool = Field(
        default=False,
        description="If True, perform case-insensitive matching.",
    )
    literal: bool = Field(
        default=False,
        description="If True, treat `pattern` as a literal substring rather than regex.",
    )
    output_mode: Literal["content", "files_with_matches", "count"] = Field(
        default="content",
        description="'content' returns matching lines with line numbers; 'files_with_matches' returns paths; 'count' returns match counts.",
    )
    max_matches: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Maximum number of matching lines or files to return.",
    )


@tool("ls", args_schema=LsInput)
def ls_tool(path: str = "/", details: bool = False) -> str:
    """List all live files (and optional metadata) under the specified virtual directory path."""
    del details
    return path


@tool("read_file", args_schema=ReadFileInput)
def read_file_tool(
    path: str,
    offset: int = 0,
    limit: int | None = None,
    line_numbers: bool = False,
) -> str:
    """Read UTF-8 contents of a file in the sandboxed virtual file system (supports offset/limit pagination and line numbers)."""
    del offset, limit, line_numbers
    return path


@tool("write_file", args_schema=WriteFileInput)
def write_file_tool(path: str, content: str) -> str:
    """Write or overwrite a file in the sandboxed virtual file system."""
    return f"{path}:{len(content)}"


@tool("edit_file", args_schema=EditFileInput)
def edit_file_tool(
    path: str,
    old_text: str,
    new_text: str,
    replace_all: bool = False,
) -> str:
    """Replace exact text inside an existing file in the sandboxed virtual file system."""
    return f"{path}:{replace_all}:{len(old_text)}->{len(new_text)}"


@tool("delete_file", args_schema=DeleteFileInput)
def delete_file_tool(path: str, recursive: bool = False) -> str:
    """Delete a file (or directory tree when recursive=True) from the sandboxed virtual file system."""
    del recursive
    return path


@tool("glob", args_schema=GlobInput)
def glob_tool(pattern: str, path: str = "/") -> str:
    """Find virtual files matching a glob pattern (supports `**`)."""
    del path
    return pattern


@tool("grep", args_schema=GrepInput)
def grep_tool(
    pattern: str,
    path: str = "/",
    glob: str | None = None,
    ignore_case: bool = False,
    literal: bool = False,
    output_mode: Literal["content", "files_with_matches", "count"] = "content",
    max_matches: int = 100,
) -> str:
    """Search virtual file contents by regex or literal string with optional glob filtering."""
    del path, glob, ignore_case, literal, output_mode, max_matches
    return pattern


def get_orchestrator_fs_tools() -> list[BaseTool]:
    """Return all 7 VFS tool schemas for the orchestrator agent."""
    return [
        ls_tool,
        read_file_tool,
        write_file_tool,
        edit_file_tool,
        delete_file_tool,
        glob_tool,
        grep_tool,
    ]


def get_worker_fs_tools() -> list[BaseTool]:
    """Return the restricted VFS tool schemas for sub-agent workers (no delete_file)."""
    return [
        ls_tool,
        read_file_tool,
        write_file_tool,
        edit_file_tool,
        glob_tool,
        grep_tool,
    ]


def _coerce_bool(value: Any, *, default: bool = False) -> bool:
    """Safely parse boolean arguments so string `'false'` never evaluates as True."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off", ""):
            return False
    return bool(value)


async def execute_fs_tool(
    name: str,
    args: dict[str, Any],
    session: VFSSession,
) -> str:
    """Execute a VFS tool call against `session` and return a string result."""
    if name == "ls":
        target = str(args.get("path", "/"))
        details = _coerce_bool(args.get("details", False), default=False)
        if details and hasattr(session, "ls_detailed"):
            entries = await session.ls_detailed(target)
            return json.dumps({"path": target, "entries": entries})
        files = await session.ls(target)
        return json.dumps({"path": target, "files": files})

    if name == "read_file":
        target = str(args["path"])
        offset = int(args.get("offset", 0) or 0)
        raw_limit = args.get("limit")
        limit = int(raw_limit) if raw_limit is not None else None
        line_numbers = _coerce_bool(args.get("line_numbers", False), default=False)
        return await session.read_file(
            target,
            offset=offset,
            limit=limit,
            line_numbers=line_numbers,
        )

    if name == "write_file":
        target = str(args["path"])
        content = str(args.get("content", ""))
        delta = await session.write_file(target, content)
        norm_path = next(iter(delta.keys()))
        return f"Wrote {len(content)} chars to {norm_path}"

    if name == "edit_file":
        target = str(args["path"])
        old_text = str(args["old_text"])
        new_text = str(args["new_text"])
        replace_all = _coerce_bool(args.get("replace_all", False), default=False)
        delta = await session.edit_file(
            target,
            old_text,
            new_text,
            replace_all=replace_all,
        )
        norm_path = next(iter(delta.keys()))
        updated_entry = delta[norm_path]
        size = len(updated_entry.get("content", ""))
        repl = int(getattr(session, "last_edit_replacements", 1) or 1)
        return f"Edited {norm_path} ({repl} replacement(s), {size} chars)"

    if name == "delete_file":
        target = str(args["path"])
        recursive = _coerce_bool(args.get("recursive", False), default=False)
        delta = await session.delete_file(target, recursive=recursive)
        deleted_paths = sorted(delta.keys())
        if len(deleted_paths) == 1:
            return f"Deleted {deleted_paths[0]}"
        return f"Deleted {len(deleted_paths)} files under {target}: {', '.join(deleted_paths)}"

    if name == "glob":
        pattern = str(args["pattern"])
        base_path = str(args.get("path", "/"))
        matches = await session.glob(pattern, path=base_path)
        return json.dumps({"path": base_path, "pattern": pattern, "files": matches, "count": len(matches)})

    if name == "grep":
        pattern = str(args["pattern"])
        base_path = str(args.get("path", "/"))
        glob_pat = args.get("glob")
        ignore_case = _coerce_bool(args.get("ignore_case", False), default=False)
        literal = _coerce_bool(args.get("literal", False), default=False)
        output_mode = str(args.get("output_mode") or "content")
        max_matches = int(args.get("max_matches", 100) or 100)
        res = await session.grep(
            pattern,
            path=base_path,
            glob_pattern=str(glob_pat) if glob_pat else None,
            ignore_case=ignore_case,
            literal=literal,
            output_mode=output_mode,  # type: ignore[arg-type]
            max_matches=max_matches,
        )
        return json.dumps(res, ensure_ascii=False)

    raise ValueError(f"Unknown VFS tool: {name!r}")
