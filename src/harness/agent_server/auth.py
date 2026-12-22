"""API Key authentication, tenant enforcement, admin RBAC, and rate limiting for AgentServer."""

from __future__ import annotations

import hmac
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import HTTPException, Request, status

from harness.core.settings import Settings

PrincipalRole = Literal["user", "admin"]


@dataclass(frozen=True, slots=True)
class AuthPrincipal:
    """Authenticated caller identity extracted from Bearer / X-API-Key credentials."""

    user_id: str | None
    role: PrincipalRole = "user"
    authenticated: bool = False

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def _parse_api_key_entries(
    raw_user_keys: str,
    raw_admin_keys: str,
) -> list[tuple[str, str | None, PrincipalRole]]:
    """Parse comma-separated key definitions into `(secret_key, user_id, role)` tuples.

    Supported formats for `HARNESS_API_KEYS`:
    - `secret` -> `(secret, None, "user")` (user key; caller may specify own user_id)
    - `user_id:secret` -> `(secret, user_id, "user")` (tenant-pinned key)
    - `user_id:secret:admin` -> `(secret, user_id, "admin")`

    `HARNESS_ADMIN_API_KEYS` accepts `secret` or `user_id:secret` and always grants `"admin"`.
    """
    entries: list[tuple[str, str | None, PrincipalRole]] = []

    for chunk in (raw_user_keys or "").split(","):
        item = chunk.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) == 1:
            entries.append((parts[0].strip(), None, "user"))
        elif len(parts) == 2:
            entries.append((parts[1].strip(), parts[0].strip() or None, "user"))
        else:
            role_raw = parts[2].strip().lower()
            role: PrincipalRole = "admin" if role_raw == "admin" else "user"
            entries.append((parts[1].strip(), parts[0].strip() or None, role))

    for chunk in (raw_admin_keys or "").split(","):
        item = chunk.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) == 1:
            entries.append((parts[0].strip(), "admin", "admin"))
        else:
            entries.append((parts[1].strip(), parts[0].strip() or "admin", "admin"))

    return [(k, uid, role) for k, uid, role in entries if k]


def extract_api_key_from_request(request: Request) -> str | None:
    """Extract Bearer token or `X-API-Key` header from an incoming HTTP request."""
    auth_header = request.headers.get("authorization") or ""
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    api_key = (request.headers.get("x-api-key") or "").strip()
    return api_key or None


class APIKeyAuthenticator:
    """Constant-time Bearer / X-API-Key authenticator with tenant & admin RBAC enforcement."""

    def __init__(self, settings: Settings) -> None:
        self._mode = settings.harness_auth_mode
        raw_user = (
            settings.harness_api_keys.get_secret_value()
            if settings.harness_api_keys is not None
            else ""
        )
        raw_admin = (
            settings.harness_admin_api_keys.get_secret_value()
            if settings.harness_admin_api_keys is not None
            else ""
        )
        self._entries = _parse_api_key_entries(raw_user, raw_admin)

    @property
    def is_enabled(self) -> bool:
        """Return True when authentication is actively enforced for requests."""
        if self._mode == "disabled":
            return False
        if self._mode == "api_key":
            return True
        # "auto": enforce automatically whenever any API/admin keys are configured
        return bool(self._entries)

    def authenticate(self, request: Request) -> AuthPrincipal:
        """Authenticate `request` or raise `HTTPException(401)` when auth is enabled."""
        if not self.is_enabled:
            return AuthPrincipal(user_id=None, role="admin", authenticated=False)

        presented = extract_api_key_from_request(request)
        if not presented:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing Bearer token or X-API-Key header.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        for secret, user_id, role in self._entries:
            if hmac.compare_digest(presented, secret):
                return AuthPrincipal(user_id=user_id, role=role, authenticated=True)

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    def require_admin(self, request: Request) -> AuthPrincipal:
        """Authenticate and require `role='admin'` (returns 403 for non-admin callers)."""
        principal = self.authenticate(request)
        if self.is_enabled and not principal.is_admin:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin privileges are required for this endpoint.",
            )
        return principal


def enforce_tenant_user_id(
    principal: AuthPrincipal,
    requested_user_id: str | None,
) -> str:
    """Resolve and enforce tenant `user_id` ownership for authenticated non-admin principals."""
    if not principal.authenticated or principal.is_admin or principal.user_id is None:
        return requested_user_id or "default_user"

    # Tenant-pinned non-admin user may NOT spoof another user_id
    if (
        requested_user_id
        and requested_user_id != "default_user"
        and requested_user_id != principal.user_id
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Authenticated user {principal.user_id!r} cannot act as "
                f"user_id={requested_user_id!r}."
            ),
        )
    return principal.user_id


def assert_owns_resource(
    principal: AuthPrincipal,
    owner_user_id: str,
    *,
    resource_label: str = "resource",
) -> None:
    """Block cross-tenant reads/mutations when a non-admin tenant-pinned key accesses another user's resource."""
    if not principal.authenticated or principal.is_admin or principal.user_id is None:
        return
    if owner_user_id != principal.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Access denied to {resource_label} owned by another user.",
        )


class SlidingWindowRateLimiter:
    """Lightweight per-client 60-second sliding-window rate limiter."""

    def __init__(self, requests_per_minute: int) -> None:
        self._rpm = max(0, int(requests_per_minute))
        self._windows: dict[str, deque[float]] = {}

    @property
    def enabled(self) -> bool:
        return self._rpm > 0

    def check(self, client_key: str) -> tuple[bool, int]:
        """Return `(allowed, retry_after_seconds)` for `client_key`."""
        if not self.enabled:
            return True, 0
        now = time.monotonic()
        cutoff = now - 60.0
        bucket = self._windows.setdefault(client_key, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self._rpm:
            retry_after = max(1, int(60.0 - (now - bucket[0])) + 1)
            return False, retry_after
        bucket.append(now)
        return True, 0


def get_authenticator(request: Request) -> APIKeyAuthenticator:
    """Resolve `APIKeyAuthenticator` from `app.state` (lazily built from runtime settings)."""
    auth = getattr(request.app.state, "authenticator", None)
    if isinstance(auth, APIKeyAuthenticator):
        return auth
    runtime = getattr(request.app.state, "runtime", None)
    settings = getattr(runtime, "settings", None) if runtime is not None else None
    auth = APIKeyAuthenticator(settings or Settings(_env_file=None))
    request.app.state.authenticator = auth
    return auth


def require_auth(request: Request) -> AuthPrincipal:
    """FastAPI dependency enforcing API key auth when enabled."""
    return get_authenticator(request).authenticate(request)


def require_admin(request: Request) -> AuthPrincipal:
    """FastAPI dependency enforcing admin privileges when auth is enabled."""
    return get_authenticator(request).require_admin(request)
