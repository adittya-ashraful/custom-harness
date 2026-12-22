"""Virtual File System path normalization and confinement for LangGraph StateBackend."""

from __future__ import annotations

import posixpath
import re
from typing import Iterable
from urllib.parse import unquote

MAX_VFS_PATH_LENGTH = 512

# Host OS prefixes blocked to prevent LLM hallucinations from polluting virtual state keys.
# Note: Remove "/tmp" here if you want agents to use "/tmp" as an in-memory scratch folder.
_FORBIDDEN_HOST_PREFIXES = (
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/root",
    "/home",
    "/tmp",
    "/var",
    "/usr",
    "/boot",
    "/run",
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class PathTraversalError(PermissionError):
    """Raised when a VFS state path attempts to escape its root/scope or is malformed."""


def _fully_unquote(value: str, max_rounds: int = 3) -> str:
    """Decode percent-encoded strings iteratively to catch double-encoding tricks."""
    current = value
    for _ in range(max_rounds):
        nxt = unquote(current)
        if nxt == current:
            break
        current = nxt
    return current


def normalize_vfs_path(
    path: str,
    *,
    allow_root: bool = False,
    default_dir: str = "/",
    block_host_prefixes: bool = True,
) -> str:
    """Normalize a virtual path to a canonical POSIX key rooted at `/` for state dict storage.

    Guarantees deterministic dictionary keys so `FileEntry` and `Tombstone` records
    always match inside LangGraph's VFS reducer.
    """
    if not isinstance(path, str):
        raise PathTraversalError(f"VFS path must be a string, got {type(path).__name__}.")

    # Validate default_dir first so relative resolution cannot inherit an unsafe base
    canonical_default = "/"
    if default_dir != "/":
        canonical_default = normalize_vfs_path(
            default_dir,
            allow_root=True,
            default_dir="/",
            block_host_prefixes=block_host_prefixes,
        )

    raw = path.strip()
    if not raw or raw == ".":
        if allow_root:
            return canonical_default
        raise PathTraversalError("VFS file path cannot be empty or '.'.")

    if len(raw) > MAX_VFS_PATH_LENGTH:
        raise PathTraversalError(
            f"VFS path exceeds maximum length of {MAX_VFS_PATH_LENGTH} characters."
        )

    if not allow_root and raw.endswith("/"):
        raise PathTraversalError(f"VFS file path cannot end with '/': {path!r}")

    decoded = _fully_unquote(raw)
    for candidate in (raw, decoded):
        if "\x00" in candidate or any(ord(ch) < 32 for ch in candidate):
            raise PathTraversalError(f"VFS path contains NUL or control characters: {path!r}")
        if "\\" in candidate:
            raise PathTraversalError(f"Backslashes are forbidden in VFS paths: {path!r}")
        if candidate.startswith("~") or _WINDOWS_DRIVE_RE.match(candidate):
            raise PathTraversalError(
                f"Host-relative or drive-prefixed paths are forbidden: {path!r}"
            )
        if any(seg == ".." for seg in candidate.split("/")):
            raise PathTraversalError(f"Path traversal ('..') is forbidden in VFS path: {path!r}")

    # Resolve relative paths against validated default_dir
    if not raw.startswith("/"):
        combined = f"{canonical_default.rstrip('/')}/{raw}"
    else:
        combined = raw

    if "//" in combined:
        raise PathTraversalError(f"Empty path segments ('//') are forbidden in VFS path: {path!r}")

    normalized = posixpath.normpath(combined)
    if not normalized.startswith("/"):
        normalized = f"/{normalized}"

    if normalized == "/":
        if allow_root:
            return "/"
        raise PathTraversalError("VFS file operation requires a file path, not '/'.")

    if block_host_prefixes:
        decoded_combined = (
            f"{canonical_default.rstrip('/')}/{decoded}"
            if not decoded.startswith("/")
            else decoded
        )
        decoded_norm = posixpath.normpath(decoded_combined)
        if not decoded_norm.startswith("/"):
            decoded_norm = f"/{decoded_norm}"

        for check_path in (normalized.lower(), decoded_norm.lower()):
            for prefix in _FORBIDDEN_HOST_PREFIXES:
                if check_path == prefix or check_path.startswith(f"{prefix}/"):
                    raise PathTraversalError(
                        f"Access to reserved host path {prefix!r} is forbidden: {path!r}"
                    )

    return normalized


def resolve_scoped_state_path(
    vfs_path: str,
    *,
    scope_root: str = "/",
    allow_root: bool = False,
    block_host_prefixes: bool = True,
) -> str:
    """Scope confinement for in-state (memory) VFS paths.

    Normalizes `vfs_path` and guarantees the resulting state key stays strictly inside
    `scope_root` (e.g. restricting a sub-agent to `/work/<task_id>`).
    """
    canonical_scope = normalize_vfs_path(
        scope_root,
        allow_root=True,
        default_dir="/",
        block_host_prefixes=block_host_prefixes,
    )

    normalized = normalize_vfs_path(
        vfs_path,
        allow_root=allow_root,
        default_dir=canonical_scope,
        block_host_prefixes=block_host_prefixes,
    )

    if canonical_scope != "/":
        in_scope = normalized == canonical_scope or normalized.startswith(f"{canonical_scope}/")
        if not in_scope:
            raise PathTraversalError(
                f"Path {normalized!r} escapes allowed workspace scope {canonical_scope!r}."
            )
        if not allow_root and normalized == canonical_scope:
            raise PathTraversalError(
                f"Target {normalized!r} resolves to workspace scope directory, not a file."
            )

    return normalized


def is_path_in_directory(file_path: str, directory: str = "/") -> bool:
    """Safely check if a canonical file key belongs under `directory` for in-memory `ls()`.

    Prevents false prefix matches such as `/src_backup/a.py` matching `/src`.
    """
    clean_dir = normalize_vfs_path(directory, allow_root=True)
    if clean_dir == "/":
        return True
    return file_path == clean_dir or file_path.startswith(f"{clean_dir}/")


def assert_no_path_collision(target_path: str, live_paths: Iterable[str]) -> None:
    """Prevent file/directory collisions inside a flat in-memory state dictionary.

    Blocks creating `/src/auth.py` if `/src` is already a live file, and blocks
    creating `/src` if `/src/auth.py` already exists.
    """
    target_prefix = f"{target_path}/"
    for existing in live_paths:
        if existing == target_path:
            continue
        if existing.startswith(target_prefix):
            raise PathTraversalError(
                f"Cannot write file {target_path!r}: it conflicts with existing directory path {existing!r}."
            )
        if target_path.startswith(f"{existing}/"):
            raise PathTraversalError(
                f"Cannot write file {target_path!r}: parent {existing!r} is already an existing file."
            )