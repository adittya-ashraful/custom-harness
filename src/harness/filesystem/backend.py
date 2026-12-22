"""In-memory VFS backend stored in checkpointed LangGraph state."""

from __future__ import annotations

import re
from typing import Any, Literal

from harness.core.config import RunContext
from harness.core.events import emit_custom_event, parse_todo_counts
from harness.core.paths import assert_no_path_collision, normalize_vfs_path
from harness.state import (
    VFSRecord,
    is_live_file,
    make_file_entry,
    make_tombstone,
    merge_files,
)


def _compile_glob_regex(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX glob pattern supporting `*`, `?`, `[...]`, and recursive `**`."""
    pat = pattern.strip()
    if not pat:
        raise ValueError("Glob pattern cannot be empty.")
    # Convert POSIX glob to regex while supporting `**/` matching 0+ directories
    i = 0
    n = len(pat)
    out: list[str] = ["^"]
    while i < n:
        ch = pat[i]
        if ch == "*":
            if i + 1 < n and pat[i + 1] == "*":
                if i + 2 < n and pat[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pat[j] in ("!", "^"):
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(ch))
                i += 1
            else:
                body = pat[i + 1 : j].replace("\\", "\\\\")
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append(f"[{body}]")
                i = j + 1
        else:
            out.append(re.escape(ch))
            i += 1
    out.append("$")
    return re.compile("".join(out))


class MemoryVFSSession:
    """Copy-on-write session over a checkpointed `state['files']` dictionary."""

    def __init__(
        self,
        base_files: dict[str, VFSRecord] | None = None,
        *,
        writer: str = "orchestrator",
        default_dir: str = "/",
        emit_events: bool = True,
    ) -> None:
        self._base: dict[str, VFSRecord] = merge_files(base_files, None)
        self._delta: dict[str, VFSRecord] = {}
        self._writer = writer
        self._default_dir = default_dir
        self._emit_events = emit_events
        self._last_edit_replacements: int = 0

    @property
    def writer(self) -> str:
        return self._writer

    @property
    def default_dir(self) -> str:
        return self._default_dir

    @property
    def delta(self) -> dict[str, VFSRecord]:
        return merge_files(self._delta, None)

    @property
    def last_edit_replacements(self) -> int:
        return self._last_edit_replacements

    def _effective_view(self) -> dict[str, VFSRecord]:
        return merge_files(self._base, self._delta)

    async def ls(self, path: str = "/") -> list[str]:
        norm_dir = normalize_vfs_path(path, allow_root=True, default_dir=self._default_dir)
        view = self._effective_view()
        prefix = "/" if norm_dir == "/" else f"{norm_dir}/"
        results: list[str] = []
        for file_path, record in view.items():
            if not is_live_file(record):
                continue
            if norm_dir == "/" or file_path == norm_dir or file_path.startswith(prefix):
                results.append(file_path)
        return sorted(results)

    async def ls_detailed(self, path: str = "/") -> list[dict[str, Any]]:
        """List immediate subdirectories and live files under `path` with size and timestamps."""
        norm_dir = normalize_vfs_path(path, allow_root=True, default_dir=self._default_dir)
        view = self._effective_view()
        prefix = "/" if norm_dir == "/" else f"{norm_dir}/"
        entries: list[dict[str, Any]] = []
        seen_dirs: set[str] = set()

        for file_path in sorted(view.keys()):
            record = view[file_path]
            if not is_live_file(record):
                continue
            if norm_dir != "/" and file_path != norm_dir and not file_path.startswith(prefix):
                continue

            if file_path == norm_dir:
                entries.append(
                    {
                        "path": file_path,
                        "is_dir": False,
                        "size": len(record["content"]),
                        "updated_at": record.get("updated_at"),
                        "writer": record.get("writer"),
                    }
                )
                continue

            rel = file_path[len(prefix) :] if prefix != "/" else file_path.lstrip("/")
            if "/" in rel:
                first_seg = rel.split("/", 1)[0]
                dir_path = f"{prefix.rstrip('/')}/{first_seg}"
                if dir_path not in seen_dirs:
                    seen_dirs.add(dir_path)
                    entries.append(
                        {
                            "path": dir_path,
                            "is_dir": True,
                            "size": 0,
                            "updated_at": None,
                            "writer": None,
                        }
                    )
            entries.append(
                {
                    "path": file_path,
                    "is_dir": False,
                    "size": len(record["content"]),
                    "updated_at": record.get("updated_at"),
                    "writer": record.get("writer"),
                }
            )

        entries.sort(key=lambda e: (not e["is_dir"], e["path"]))
        return entries

    async def exists(self, path: str) -> bool:
        norm = normalize_vfs_path(path, default_dir=self._default_dir)
        view = self._effective_view()
        return is_live_file(view.get(norm))

    async def read_file(
        self,
        path: str,
        *,
        offset: int = 0,
        limit: int | None = None,
        line_numbers: bool = False,
        max_line_chars: int = 2000,
    ) -> str:
        norm = normalize_vfs_path(path, default_dir=self._default_dir)
        view = self._effective_view()
        record = view.get(norm)
        if not is_live_file(record):
            raise FileNotFoundError(f"VFS file not found: {norm}")
        content = record["content"]

        # Exact backwards-compatible fast path when no pagination/formatting requested
        if offset == 0 and limit is None and not line_numbers:
            return content

        lines = content.splitlines()
        total_lines = len(lines)
        start = max(0, int(offset))
        end = total_lines if limit is None else min(total_lines, start + max(1, int(limit)))
        sliced = lines[start:end]

        formatted: list[str] = []
        cap = max(80, int(max_line_chars))
        for idx, line in enumerate(sliced, start=start + 1):
            clipped = f"{line[:cap]}... [line truncated]" if len(line) > cap else line
            if line_numbers:
                formatted.append(f"{idx:>6}\t{clipped}")
            else:
                formatted.append(clipped)

        text = "\n".join(formatted)
        if end < total_lines:
            text += (
                f"\n\n... [showing lines {start + 1}-{end} of {total_lines}; "
                f"pass offset={end} to read more]"
            )
        return text

    async def glob(self, pattern: str, *, path: str = "/") -> list[str]:
        """Match live VFS files under `path` against POSIX glob `pattern` (supports `**`)."""
        norm_dir = normalize_vfs_path(path, allow_root=True, default_dir=self._default_dir)
        raw_pat = pattern.strip()
        if not raw_pat:
            raise ValueError("glob requires a non-empty pattern.")

        if raw_pat.startswith("/"):
            regex = _compile_glob_regex(raw_pat)
            match_full = True
        else:
            regex = _compile_glob_regex(raw_pat)
            match_full = False

        prefix = "/" if norm_dir == "/" else f"{norm_dir}/"
        files = await self.ls(norm_dir)
        matched: list[str] = []
        for fpath in files:
            target = fpath if match_full else (fpath[len(prefix) :] if prefix != "/" else fpath.lstrip("/"))
            if regex.match(target):
                matched.append(fpath)
        return sorted(matched)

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
        """Search live VFS files for regex or literal `pattern`."""
        if not pattern:
            raise ValueError("grep requires a non-empty pattern.")
        flags = re.IGNORECASE if ignore_case else 0
        try:
            compiled = re.compile(re.escape(pattern) if literal else pattern, flags)
        except re.error as exc:
            raise ValueError(f"Invalid regex pattern {pattern!r}: {exc}") from exc

        if glob_pattern:
            candidate_files = await self.glob(glob_pattern, path=path)
        else:
            candidate_files = await self.ls(path)

        view = self._effective_view()
        matched_files: list[str] = []
        counts_by_file: dict[str, int] = {}
        content_matches: list[dict[str, Any]] = []
        total_matches = 0
        truncated = False
        cap = max(1, int(max_matches))

        for fpath in candidate_files:
            rec = view.get(fpath)
            if not is_live_file(rec):
                continue
            file_hits = 0
            for line_no, line in enumerate(rec["content"].splitlines(), start=1):
                if compiled.search(line):
                    file_hits += 1
                    total_matches += 1
                    if output_mode == "content":
                        if len(content_matches) < cap:
                            clipped = line[:400] + "..." if len(line) > 400 else line
                            content_matches.append(
                                {"path": fpath, "line": line_no, "text": clipped}
                            )
                        else:
                            truncated = True
            if file_hits > 0:
                matched_files.append(fpath)
                counts_by_file[fpath] = file_hits

        if output_mode == "files_with_matches":
            return {
                "mode": output_mode,
                "files": matched_files[:cap],
                "total_files": len(matched_files),
                "truncated": len(matched_files) > cap,
            }
        if output_mode == "count":
            return {
                "mode": output_mode,
                "counts": counts_by_file,
                "total_matches": total_matches,
                "total_files": len(matched_files),
            }
        return {
            "mode": output_mode,
            "matches": content_matches,
            "total_matches": total_matches,
            "total_files": len(matched_files),
            "truncated": truncated,
        }

    async def write_file(self, path: str, content: str) -> dict[str, VFSRecord]:
        norm = normalize_vfs_path(path, default_dir=self._default_dir)
        view = self._effective_view()
        live_paths = [p for p, rec in view.items() if is_live_file(rec)]
        assert_no_path_collision(norm, live_paths)
        entry = make_file_entry(content, writer=self._writer)
        self._delta[norm] = entry
        if self._emit_events:
            emit_custom_event(
                "file_written",
                {"path": norm, "size": len(content), "writer": self._writer},
            )
            if norm == "/todo.md":
                counts = parse_todo_counts(content)
                emit_custom_event(
                    "todo_updated",
                    {"path": norm, "content": content, **counts},
                )
        return {norm: dict(entry)}

    async def edit_file(
        self,
        path: str,
        old_text: str,
        new_text: str,
        *,
        replace_all: bool = False,
    ) -> dict[str, VFSRecord]:
        norm = normalize_vfs_path(path, default_dir=self._default_dir)
        current = await self.read_file(norm)
        if not old_text:
            raise ValueError("old_text in edit_file cannot be empty.")
        if old_text == new_text:
            raise ValueError("new_text must differ from old_text in edit_file (no-op edit).")
        occurrences = current.count(old_text)
        if occurrences == 0:
            raise ValueError(f"Target text not found in {norm}.")
        if occurrences > 1 and not replace_all:
            raise ValueError(
                f"Target text appears {occurrences} times in {norm}; "
                "set replace_all=True or provide more surrounding context."
            )
        if replace_all:
            updated = current.replace(old_text, new_text)
            replaced_count = occurrences
        else:
            updated = current.replace(old_text, new_text, 1)
            replaced_count = 1
        self._last_edit_replacements = replaced_count

        entry = make_file_entry(updated, writer=self._writer)
        self._delta[norm] = entry
        if self._emit_events:
            emit_custom_event(
                "file_edited",
                {
                    "path": norm,
                    "size": len(updated),
                    "writer": self._writer,
                    "replacements": replaced_count,
                },
            )
            if norm == "/todo.md":
                counts = parse_todo_counts(updated)
                emit_custom_event(
                    "todo_updated",
                    {"path": norm, "content": updated, **counts},
                )
        return {norm: dict(entry)}

    async def delete_file(self, path: str, *, recursive: bool = False) -> dict[str, VFSRecord]:
        norm = normalize_vfs_path(path, allow_root=recursive, default_dir=self._default_dir)
        view = self._effective_view()
        targets: list[str] = []

        if norm != "/" and is_live_file(view.get(norm)):
            targets = [norm]
        elif recursive:
            prefix = "/" if norm == "/" else f"{norm}/"
            targets = sorted(
                p
                for p, rec in view.items()
                if is_live_file(rec) and (norm == "/" or p.startswith(prefix))
            )

        if not targets:
            raise FileNotFoundError(f"Cannot delete non-existent VFS path: {norm}")

        deleted_delta: dict[str, VFSRecord] = {}
        for target in targets:
            tomb = make_tombstone(writer=self._writer)
            self._delta[target] = tomb
            deleted_delta[target] = dict(tomb)
            if self._emit_events:
                emit_custom_event(
                    "file_deleted",
                    {"path": target, "writer": self._writer},
                )
                if target == "/todo.md":
                    emit_custom_event(
                        "todo_updated",
                        {
                            "path": "/todo.md",
                            "content": "",
                            "total": 0,
                            "completed": 0,
                            "in_progress": 0,
                            "pending": 0,
                        },
                    )
        return deleted_delta

    async def snapshot(self) -> dict[str, VFSRecord]:
        return self._effective_view()


class MemoryBackend:
    """VFS backend backed by checkpointed graph state."""

    @property
    def kind(self) -> Literal["memory"]:
        return "memory"

    async def open_session(
        self,
        run_ctx: RunContext,
        state_files: dict[str, VFSRecord] | None = None,
        *,
        writer: str = "orchestrator",
        default_dir: str = "/",
    ) -> MemoryVFSSession:
        del run_ctx  # Memory state is already scoped per thread by the checkpointer
        return MemoryVFSSession(
            state_files,
            writer=writer,
            default_dir=default_dir,
            emit_events=True,
        )

    async def snapshot_base(
        self,
        run_ctx: RunContext,
        state_files: dict[str, VFSRecord] | None = None,
    ) -> dict[str, VFSRecord]:
        del run_ctx
        return merge_files(state_files, None)

    async def apply_delta(
        self,
        run_ctx: RunContext,
        delta: dict[str, VFSRecord],
    ) -> dict[str, VFSRecord]:
        del run_ctx
        return merge_files(delta, None)
