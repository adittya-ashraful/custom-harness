"""Authentication, secret redaction, OAuth 2.1 token storage, and per-user credentials."""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import os
import re
import socket
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, SupportsFloat
from urllib.parse import urlsplit

from fastmcp.client.auth import BearerAuth, ClientCredentialsOAuthProvider, OAuth
from key_value.aio.stores.memory import MemoryStore as KVMemoryStore
from langgraph.store.base import BaseStore

from harness.core.config import RunContext
from harness.mcp.config import MCPAuthConfig, MCPServerConfig

_ENV_TEMPLATE_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class MCPAuthError(RuntimeError):
    """Raised when MCP server credentials cannot be resolved or are invalid."""


_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
        "169.254.169.254",
    }
)


def _is_private_or_loopback_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str.strip("[]"))
    except ValueError:
        return False
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_mcp_url_ssrf(url: str, *, allow_private: bool = False) -> None:
    """Block SSRF attempts targeting localhost, cloud metadata, or RFC1918 private networks."""
    if allow_private:
        return
    parsed = urlsplit(url.strip())
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise PermissionError(f"Invalid MCP URL {url!r}: missing hostname.")
    if host in _BLOCKED_HOSTNAMES or host.endswith(".local") or host.endswith(".internal"):
        raise PermissionError(
            f"MCP URL host {host!r} is blocked by SSRF policy (set MCP_ALLOW_PRIVATE_URLS=true to override)."
        )
    if _is_private_or_loopback_ip(host):
        raise PermissionError(
            f"MCP URL IP {host!r} targets a private/loopback/link-local address blocked by SSRF policy."
        )
    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
        for info in infos:
            addr = str(info[4][0])
            if _is_private_or_loopback_ip(addr):
                raise PermissionError(
                    f"MCP URL host {host!r} resolves to private/loopback IP {addr!r} blocked by SSRF policy."
                )
    except PermissionError:
        raise
    except OSError:
        # DNS may be unavailable in offline/unit environments; literal host/IP checks still ran above.
        pass


def validate_env_template_allowlist(
    raw_map: Mapping[str, str],
    *,
    allowed_prefixes: Sequence[str] = ("MCP_",),
) -> None:
    """Reject `${ENV_VAR}` references outside allowed prefixes to prevent secret exfiltration."""
    prefixes = tuple(p.strip() for p in allowed_prefixes if p.strip())
    for field_key, raw_val in raw_map.items():
        for match in _ENV_TEMPLATE_RE.finditer(str(raw_val)):
            var_name = match.group(1)
            if not prefixes or not any(var_name.startswith(pref) for pref in prefixes):
                raise PermissionError(
                    f"Environment variable reference ${{{var_name}}} in {field_key!r} is forbidden. "
                    f"Allowed prefixes: {list(prefixes)}."
                )


def _build_fernet(encryption_key: str | None) -> Any | None:
    if not encryption_key or not encryption_key.strip():
        return None
    from cryptography.fernet import Fernet

    raw = encryption_key.strip().encode("utf-8")
    try:
        return Fernet(raw)
    except Exception:
        # Derive a valid 32-byte urlsafe base64 Fernet key deterministically from arbitrary passphrase
        derived = base64.urlsafe_b64encode(hashlib.sha256(raw).digest())
        return Fernet(derived)


@dataclass(slots=True)
class ResolvedAuth:
    """Resolved runtime authentication material for an MCP connection.

    `__repr__` intentionally omits secret headers and `httpx_auth` payloads so
    credentials are never leaked into logs or tracebacks.
    """

    headers: dict[str, str] = field(default_factory=dict)
    httpx_auth: Any = None
    cache_key_scope: str = "global"

    def __repr__(self) -> str:
        header_keys = sorted(self.headers.keys())
        auth_kind = type(self.httpx_auth).__name__ if self.httpx_auth is not None else "None"
        return (
            f"ResolvedAuth(header_keys={header_keys!r}, "
            f"httpx_auth={auth_kind}, cache_key_scope={self.cache_key_scope!r})"
        )


class CredentialProvider(Protocol):
    """Async callback resolving per-user credentials for a given MCP server and `RunContext`."""

    def __call__(self, server_name: str, run_ctx: RunContext) -> Awaitable[ResolvedAuth]:
        ...


def interpolate_env_template(
    value: str,
    *,
    env: Mapping[str, str] | None = None,
    strict: bool = True,
) -> str:
    """Resolve `${ENV_VAR}` placeholders in a string from `env` (defaults to `os.environ`)."""
    source = env if env is not None else os.environ

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        resolved = source.get(var_name)
        if resolved is None:
            if strict:
                raise MCPAuthError(
                    f"Required environment variable {var_name!r} is not set for MCP credential resolution."
                )
            return match.group(0)
        return resolved

    return _ENV_TEMPLATE_RE.sub(_replace, value)


def resolve_env_map(
    raw_map: Mapping[str, str],
    *,
    env: Mapping[str, str] | None = None,
    strict: bool = True,
) -> dict[str, str]:
    """Interpolate `${ENV_VAR}` references across all values of a string mapping."""
    return {
        str(k): interpolate_env_template(str(v), env=env, strict=strict)
        for k, v in raw_map.items()
    }


def _read_secret(
    direct: Any,
    env_var: str | None,
    *,
    field_label: str,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve a secret from a `SecretStr`/str or environment variable without exposing its value."""
    if direct is not None:
        raw = direct.get_secret_value() if hasattr(direct, "get_secret_value") else str(direct)
        if raw.strip():
            return raw.strip()
    if env_var and env_var.strip():
        source = env if env is not None else os.environ
        val = source.get(env_var.strip())
        if val and val.strip():
            return val.strip()
        raise MCPAuthError(
            f"Missing MCP credential {field_label}: environment variable {env_var!r} is unset or empty."
        )
    raise MCPAuthError(f"Missing MCP credential {field_label}.")


class BaseStoreTokenStorage:
    """Persistent `AsyncKeyValue` token store backed by LangGraph `BaseStore`.

    Stores OAuth 2.1 tokens under `("mcp_oauth_tokens", collection)` with `index=False`
    so credentials are never sent to embedding models and survive restarts when backed
    by `AsyncPostgresStore`.
    """

    def __init__(
        self,
        store: BaseStore,
        *,
        default_collection: str = "default",
        encryption_key: str | None = None,
    ) -> None:
        self._store = store
        self._default_collection = default_collection
        self._fernet = _build_fernet(encryption_key)

    def _ns(self, collection: str | None) -> tuple[str, str]:
        return ("mcp_oauth_tokens", collection or self._default_collection)

    def _encode_data(self, value: Mapping[str, Any]) -> dict[str, Any]:
        if self._fernet is None:
            return {"data": dict(value), "_encrypted": False}
        plaintext = json.dumps(dict(value), separators=(",", ":")).encode("utf-8")
        token_b64 = self._fernet.encrypt(plaintext).decode("ascii")
        return {"_ciphertext": token_b64, "_encrypted": True}

    def _decode_data(self, stored: Mapping[str, Any]) -> dict[str, Any] | None:
        if stored.get("_encrypted"):
            ciphertext = stored.get("_ciphertext")
            if not isinstance(ciphertext, str) or self._fernet is None:
                return None
            try:
                raw = self._fernet.decrypt(ciphertext.encode("ascii"))
                parsed = json.loads(raw.decode("utf-8"))
                return dict(parsed) if isinstance(parsed, dict) else None
            except Exception:
                return None
        data = stored.get("data")
        return dict(data) if isinstance(data, dict) else None

    async def get(
        self,
        key: str,
        *,
        collection: str | None = None,
    ) -> dict[str, Any] | None:
        item = await self._store.aget(self._ns(collection), key)
        if item is None or not isinstance(item.value, dict):
            return None
        expires_at = item.value.get("_expires_at")
        if isinstance(expires_at, (int, float)) and time.time() >= float(expires_at):
            await self.delete(key, collection=collection)
            return None
        return self._decode_data(item.value)

    async def put(
        self,
        key: str,
        value: Mapping[str, Any],
        *,
        collection: str | None = None,
        ttl: SupportsFloat | None = None,
    ) -> None:
        expires_at = (time.time() + float(ttl)) if ttl is not None else None
        encoded = self._encode_data(value)
        payload = {
            **encoded,
            "_expires_at": expires_at,
        }
        await self._store.aput(self._ns(collection), key, payload, index=False)

    async def delete(
        self,
        key: str,
        *,
        collection: str | None = None,
    ) -> bool:
        existing = await self._store.aget(self._ns(collection), key)
        if existing is None:
            return False
        await self._store.adelete(self._ns(collection), key)
        return True

    async def ttl(
        self,
        key: str,
        *,
        collection: str | None = None,
    ) -> tuple[dict[str, Any] | None, float | None]:
        item = await self._store.aget(self._ns(collection), key)
        if item is None or not isinstance(item.value, dict):
            return None, None
        expires_at = item.value.get("_expires_at")
        if isinstance(expires_at, (int, float)):
            remaining = float(expires_at) - time.time()
            if remaining <= 0:
                await self.delete(key, collection=collection)
                return None, None
            return self._decode_data(item.value), remaining
        return self._decode_data(item.value), None

    async def get_many(
        self,
        keys: Sequence[str],
        *,
        collection: str | None = None,
    ) -> list[dict[str, Any] | None]:
        return [await self.get(k, collection=collection) for k in keys]

    async def put_many(
        self,
        keys: Sequence[str],
        values: Sequence[Mapping[str, Any]],
        *,
        collection: str | None = None,
        ttl: SupportsFloat | None = None,
    ) -> None:
        for k, v in zip(keys, values, strict=True):
            await self.put(k, v, collection=collection, ttl=ttl)

    async def delete_many(
        self,
        keys: Sequence[str],
        *,
        collection: str | None = None,
    ) -> int:
        deleted = 0
        for k in keys:
            if await self.delete(k, collection=collection):
                deleted += 1
        return deleted


class AuthResolver:
    """Resolves `MCPAuthConfig` into `ResolvedAuth` for server connections and per-user calls."""

    def __init__(
        self,
        *,
        token_store: BaseStore | None = None,
        credential_provider: CredentialProvider | None = None,
        env: Mapping[str, str] | None = None,
        encryption_key: str | None = None,
        headless: bool = True,
    ) -> None:
        self._token_storage: Any = (
            BaseStoreTokenStorage(token_store, encryption_key=encryption_key)
            if token_store is not None
            else KVMemoryStore()
        )
        self._credential_provider = credential_provider
        self._env = env
        self._headless = headless

    @property
    def token_storage(self) -> Any:
        return self._token_storage

    def set_credential_provider(self, provider: CredentialProvider | None) -> None:
        """Attach or replace the runtime per-user `CredentialProvider`."""
        self._credential_provider = provider

    def resolve_static_headers(self, config: MCPServerConfig) -> dict[str, str]:
        """Resolve `${ENV_VAR}` placeholders in server-level HTTP headers."""
        return resolve_env_map(config.headers, env=self._env, strict=True)

    def resolve_stdio_env(self, config: MCPServerConfig) -> dict[str, str]:
        """Resolve `${ENV_VAR}` placeholders in stdio subprocess env definitions."""
        return resolve_env_map(config.env, env=self._env, strict=True)

    async def resolve(
        self,
        config: MCPServerConfig,
        *,
        run_ctx: RunContext | None = None,
    ) -> ResolvedAuth:
        """Resolve authentication headers and `httpx2.Auth` provider for `config`."""
        auth_cfg: MCPAuthConfig = config.auth
        headers = self.resolve_static_headers(config)

        if auth_cfg.headers:
            headers.update(resolve_env_map(auth_cfg.headers, env=self._env, strict=True))
        if auth_cfg.secret_headers:
            for k, secret in auth_cfg.secret_headers.items():
                headers[str(k)] = secret.get_secret_value()

        if auth_cfg.type == "none":
            return ResolvedAuth(headers=headers, httpx_auth=None, cache_key_scope="global")

        if auth_cfg.type == "headers":
            return ResolvedAuth(headers=headers, httpx_auth=None, cache_key_scope="global")

        if auth_cfg.type == "bearer":
            token = _read_secret(
                auth_cfg.token,
                auth_cfg.token_env,
                field_label=f"{config.name}.bearer_token",
                env=self._env,
            )
            return ResolvedAuth(
                headers=headers,
                httpx_auth=BearerAuth(token),
                cache_key_scope="global",
            )

        if auth_cfg.type == "api_key":
            key_val = _read_secret(
                auth_cfg.token,
                auth_cfg.token_env,
                field_label=f"{config.name}.api_key",
                env=self._env,
            )
            headers[auth_cfg.header_name] = key_val
            return ResolvedAuth(headers=headers, httpx_auth=None, cache_key_scope="global")

        if auth_cfg.type == "oauth2":
            if not config.url:
                raise MCPAuthError(f"OAuth2 server {config.name!r} requires a valid `url`.")
            client_secret = None
            if auth_cfg.client_secret is not None or auth_cfg.client_secret_env:
                client_secret = _read_secret(
                    auth_cfg.client_secret,
                    auth_cfg.client_secret_env,
                    field_label=f"{config.name}.oauth2.client_secret",
                    env=self._env,
                )
            client_id = auth_cfg.client_id
            if not client_id and auth_cfg.client_id_env:
                client_id = _read_secret(
                    None,
                    auth_cfg.client_id_env,
                    field_label=f"{config.name}.oauth2.client_id",
                    env=self._env,
                )
            oauth_kwargs: dict[str, Any] = {
                "mcp_url": config.url,
                "scopes": list(auth_cfg.scopes) or None,
                "token_storage": self._token_storage,
                "callback_port": auth_cfg.callback_port,
                "callback_host": auth_cfg.callback_host,
                "client_id": client_id,
                "client_secret": client_secret,
            }
            if self._headless:
                # Prevent interactive `webbrowser.open()` from hanging headless server containers.
                async def _headless_redirect_guard(auth_url: str) -> None:
                    raise MCPAuthError(
                        f"Interactive browser OAuth2 login is disabled in headless mode for MCP server "
                        f"{config.name!r}. Authorize externally or pre-populate OAuth tokens. URL: {auth_url}"
                    )

                oauth_kwargs["redirect_handler"] = _headless_redirect_guard
            try:
                oauth_provider = OAuth(**oauth_kwargs)
            except TypeError:
                oauth_kwargs.pop("redirect_handler", None)
                oauth_provider = OAuth(**oauth_kwargs)
            return ResolvedAuth(
                headers=headers,
                httpx_auth=oauth_provider,
                cache_key_scope=f"oauth:{config.name}",
            )

        if auth_cfg.type == "oauth2_client_credentials":
            client_id = _read_secret(
                auth_cfg.client_id,
                auth_cfg.client_id_env,
                field_label=f"{config.name}.oauth2.client_id",
                env=self._env,
            )
            client_secret = _read_secret(
                auth_cfg.client_secret,
                auth_cfg.client_secret_env,
                field_label=f"{config.name}.oauth2.client_secret",
                env=self._env,
            )
            cc_provider = ClientCredentialsOAuthProvider(
                mcp_url=config.url,
                client_id=client_id,
                client_secret=client_secret,
                scopes=list(auth_cfg.scopes) or None,
                token_endpoint_auth_method=auth_cfg.token_endpoint_auth_method,
                issuer=auth_cfg.issuer,
                token_storage=self._token_storage,
            )
            return ResolvedAuth(
                headers=headers,
                httpx_auth=cc_provider,
                cache_key_scope=f"oauth_cc:{config.name}",
            )

        if auth_cfg.type == "per_user":
            if self._credential_provider is None:
                raise MCPAuthError(
                    f"MCP server {config.name!r} uses `auth.type='per_user'`, "
                    "but no CredentialProvider is configured on AuthResolver/MCPManager."
                )
            if run_ctx is None:
                raise MCPAuthError(
                    f"MCP server {config.name!r} uses `auth.type='per_user'`, "
                    "which requires a validated RunContext (user_id) per invocation."
                )
            user_auth = await self._credential_provider(config.name, run_ctx)
            merged_headers = {**headers, **user_auth.headers}
            scope = user_auth.cache_key_scope or f"user:{run_ctx.user_id}"
            if scope == "global":
                scope = f"user:{run_ctx.user_id}"
            return ResolvedAuth(
                headers=merged_headers,
                httpx_auth=user_auth.httpx_auth,
                cache_key_scope=scope,
            )

        raise MCPAuthError(f"Unsupported MCP auth type: {auth_cfg.type!r}")
