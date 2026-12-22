"""Base protocols and session interface for the Sandboxed Virtual File System."""

from __future__ import annotations

from typing import Any, Literal, Protocol

from harness.core.config import RunContext
from harness.state import VFSRecord


class VFSSession(Protocol):
    """Per-step / per-worker virtual file system session supporting core + search operations."""

    @property
    def writer(self) -> str:
        """Identifier of the actor performing mutations ('orchestrator' or task_id)."""
        ...

    @property
    def default_dir(self) -> str:
        """Default working directory for relative paths ('/' or '/work/<task_id>')."""
        ...

    @property
    def delta(self) -> dict[str, VFSRecord]:
        """Accumulated VFS mutations (FileEntry or Tombstone) produced during this session."""
        ...

    async def ls(self, path: str = "/") -> list[str]:
        """List all live virtual file paths under `path` in sorted order."""
        ...

    async def ls_detailed(self, path: str = "/") -> list[dict[str, Any]]:
        """List live files and virtual subdirectories under `path` with size and metadata."""
        ...

    async def read_file(
        self,
        path: str,
        *,
        offset: int = 0,
        limit: int | None = None,
        line_numbers: bool = False,
        max_line_chars: int = 2000,
    ) -> str:
        """Read UTF-8 content of `path` (optionally paginated with line numbers)."""
        ...

    async def glob(self, pattern: str, *, path: str = "/") -> list[str]:
        """Return live VFS paths under `path` matching glob `pattern` (supports `**`)."""
        ...

    async def grep(
        self,
        pattern: str,
        *,
        path: str = "/",
        glob_pattern: str | None = None,
        ignore_case: bool = False,
        literal: bool = False,
        output_mode: Literal["content", "files_with_matches", "count"] = "content",
        max_matches: int = 100,
    ) -> dict[str, Any]:
        """Search live VFS file contents with regex or literal matching."""
        ...

    async def exists(self, path: str) -> bool:
        """Return True if `path` exists as a live (non-tombstoned) file."""
        ...

    async def write_file(self, path: str, content: str) -> dict[str, VFSRecord]:
        """Create or overwrite `path` with `content` and emit a custom stream event."""
        ...

    async def edit_file(
        self,
        path: str,
        old_text: str,
        new_text: str,
        *,
        replace_all: bool = False,
    ) -> dict[str, VFSRecord]:
        """Replace `old_text` with `new_text` in `path` and emit a custom stream event."""
        ...

    async def delete_file(self, path: str, *, recursive: bool = False) -> dict[str, VFSRecord]:
        """Delete `path` (or directory tree when `recursive=True`), recording tombstones."""
        ...

    async def snapshot(self) -> dict[str, VFSRecord]:
        """Return a deep copy of all records (live files + tombstones) visible in this session."""
        ...


class VFSBackend(Protocol):
    """Deployment-fixed VFS backend selected once when the graph is built."""

    @property
    def kind(self) -> Literal["memory"]:
        ...

    async def open_session(
        self,
        run_ctx: RunContext,
        state_files: dict[str, VFSRecord] | None = None,
        *,
        writer: str = "orchestrator",
        default_dir: str = "/",
    ) -> VFSSession:
        """Open a VFSSession for an orchestrator node."""
        ...

    async def snapshot_base(
        self,
        run_ctx: RunContext,
        state_files: dict[str, VFSRecord] | None = None,
    ) -> dict[str, VFSRecord]:
        """Capture an isolated, deep-copied snapshot of current files for worker fan-out."""
        ...

    async def apply_delta(
        self,
        run_ctx: RunContext,
        delta: dict[str, VFSRecord],
    ) -> dict[str, VFSRecord]:
        """Commit an aggregated delta (used by the join node to persist merged worker deltas)."""
        ...
