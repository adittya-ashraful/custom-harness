"""Isolated copy-on-write OverlaySession used by parallel sub-agent workers."""

from __future__ import annotations

from harness.state import VFSRecord
from harness.filesystem.backend import MemoryVFSSession
from harness.core.paths import (
    PathTraversalError,
    normalize_vfs_path,
    resolve_scoped_state_path,
)


class OverlaySession(MemoryVFSSession):
    """Copy-on-write VFS session for a parallel sub-agent worker.

    - Never mutates the shared `base_files` dictionary.
    - Scopes relative paths to `/work/<task_id>/` by default.
    - Optionally confines ALL worker writes strictly inside `/work/<task_id>/`
      (plus an explicit `allowed_output_path` if granted by the orchestrator).
    - Blocks workers from modifying `/todo.md` (owned exclusively by the orchestrator)
      and blocks `delete_file` at the session layer as defense-in-depth in addition
      to omitting `delete_file` from the worker toolset.
    """

    def __init__(
        self,
        base_files: dict[str, VFSRecord] | None,
        *,
        task_id: str,
        emit_events: bool = True,
        confine_writes: bool = False,
        allowed_output_path: str | None = None,
    ) -> None:
        work_dir = normalize_vfs_path(f"/work/{task_id}")
        super().__init__(
            base_files=base_files,
            writer=task_id,
            default_dir=work_dir,
            emit_events=emit_events,
        )
        self._task_id = task_id
        self._confine_writes = confine_writes
        self._allowed_output_path = (
            normalize_vfs_path(allowed_output_path, default_dir=work_dir)
            if allowed_output_path and allowed_output_path.strip()
            else None
        )

    def _check_worker_write_allowed(self, norm_path: str) -> None:
        if norm_path == "/todo.md":
            raise PathTraversalError(f"Worker {self._task_id!r} is not allowed to modify /todo.md.")
        if self._confine_writes:
            if self._allowed_output_path and norm_path == self._allowed_output_path:
                return
            resolve_scoped_state_path(norm_path, scope_root=self.default_dir)

    async def write_file(self, path: str, content: str) -> dict[str, VFSRecord]:
        norm = normalize_vfs_path(path, default_dir=self.default_dir)
        self._check_worker_write_allowed(norm)
        return await super().write_file(norm, content)

    async def edit_file(
        self,
        path: str,
        old_text: str,
        new_text: str,
        *,
        replace_all: bool = False,
    ) -> dict[str, VFSRecord]:
        norm = normalize_vfs_path(path, default_dir=self.default_dir)
        self._check_worker_write_allowed(norm)
        return await super().edit_file(norm, old_text, new_text, replace_all=replace_all)

    async def delete_file(self, path: str, *, recursive: bool = False) -> dict[str, VFSRecord]:
        del path, recursive
        raise PermissionError(f"Worker {self._task_id!r} is restricted from deleting files.")
