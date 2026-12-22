"""Transport builders and shared httpx2 connection pooling for MCP 2.0 servers."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import httpx2
from fastmcp.client import Client as FastMCPClient
from fastmcp.client.transports import (
    ClientTransport,
    FastMCPTransport,
    SSETransport,
    StdioTransport,
    StreamableHttpTransport,
)

from harness.core.settings import ConfigurationError
from harness.mcp.config import MCPServerConfig

if TYPE_CHECKING:
    from harness.mcp.auth import ResolvedAuth

# Restricted baseline env allowlist for local stdio subprocesses to avoid leaking
# unintended host credentials into third-party MCP server processes.
SAFE_STDIO_ENV_KEYS = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "TEMP",
        "TMP",
        "SYSTEMROOT",
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "UV_CACHE_DIR",
    }
)


class _BorrowedHTTPTransport(httpx2.AsyncBaseTransport):
    """Non-closing wrapper lending a shared `httpx2.AsyncHTTPTransport` to a FastMCP client."""

    def __init__(self, pool: httpx2.AsyncHTTPTransport) -> None:
        self._pool = pool

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        return await self._pool.handle_async_request(request)

    async def aclose(self) -> None:
        # Shared pool lifecycle is owned by `SharedHTTPPool`, never by individual clients.
        return None


class SharedHTTPPool:
    """Owns shared `httpx2.AsyncHTTPTransport` pools (verified and unverified) across MCP servers."""

    def __init__(
        self,
        *,
        max_connections: int = 100,
        max_keepalive_connections: int = 20,
        keepalive_expiry: float = 15.0,
    ) -> None:
        self._limits = httpx2.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive_connections,
            keepalive_expiry=keepalive_expiry,
        )
        self._verified_pool: httpx2.AsyncHTTPTransport | None = None
        self._unverified_pool: httpx2.AsyncHTTPTransport | None = None

    def _get_pool(self, *, verify: bool) -> httpx2.AsyncHTTPTransport:
        if verify:
            if self._verified_pool is None:
                self._verified_pool = httpx2.AsyncHTTPTransport(verify=True, limits=self._limits)
            return self._verified_pool
        if self._unverified_pool is None:
            self._unverified_pool = httpx2.AsyncHTTPTransport(verify=False, limits=self._limits)
        return self._unverified_pool

    def make_client_factory(self, *, verify: bool = True) -> Any:
        """Return an `httpx_client_factory` drawing connections from the shared pool."""
        pool = self._get_pool(verify=verify)

        def _factory(**kwargs: Any) -> httpx2.AsyncClient:
            # Remove `verify` when passing a custom transport since httpx2 binds SSL on transport.
            kwargs.pop("verify", None)
            kwargs.pop("transport", None)
            return httpx2.AsyncClient(transport=_BorrowedHTTPTransport(pool), **kwargs)

        return _factory

    async def aclose(self) -> None:
        """Close all underlying HTTP connection pools cleanly."""
        if self._verified_pool is not None:
            await self._verified_pool.aclose()
            self._verified_pool = None
        if self._unverified_pool is not None:
            await self._unverified_pool.aclose()
            self._unverified_pool = None


def _build_safe_stdio_env(explicit_env: dict[str, str]) -> dict[str, str]:
    """Construct a sanitized subprocess environment combining safe baseline keys and explicit env."""
    env: dict[str, str] = {}
    for key in SAFE_STDIO_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    for key, val in explicit_env.items():
        env[str(key)] = str(val)
    return env


def build_transport(
    config: MCPServerConfig,
    *,
    resolved_auth: ResolvedAuth | None = None,
    shared_pool: SharedHTTPPool | None = None,
    resolved_env: dict[str, str] | None = None,
) -> ClientTransport:
    """Build the explicit FastMCP transport for a single `MCPServerConfig`."""
    merged_headers: dict[str, str] = {}
    if config.headers:
        merged_headers.update(config.headers)
    if resolved_auth is not None and resolved_auth.headers:
        merged_headers.update(resolved_auth.headers)

    auth_arg = resolved_auth.httpx_auth if resolved_auth is not None else None
    client_factory = (
        shared_pool.make_client_factory(verify=config.verify_ssl)
        if shared_pool is not None
        else None
    )

    if config.transport == "streamable_http":
        assert config.url is not None
        http_kwargs: dict[str, Any] = {
            "url": config.url,
            "headers": merged_headers or None,
            "auth": auth_arg,
            "max_sse_event_size": config.max_sse_event_size,
        }
        if client_factory is not None:
            http_kwargs["httpx_client_factory"] = client_factory
        else:
            http_kwargs["verify"] = config.verify_ssl
        return StreamableHttpTransport(**http_kwargs)

    if config.transport == "sse":
        assert config.url is not None
        sse_kwargs: dict[str, Any] = {
            "url": config.url,
            "headers": merged_headers or None,
            "auth": auth_arg,
        }
        if client_factory is not None:
            sse_kwargs["httpx_client_factory"] = client_factory
        else:
            sse_kwargs["verify"] = config.verify_ssl
        return SSETransport(**sse_kwargs)

    if config.transport == "stdio":
        assert config.command is not None
        sub_env = _build_safe_stdio_env(resolved_env if resolved_env is not None else config.env)
        return StdioTransport(
            command=config.command,
            args=list(config.args),
            env=sub_env,
            cwd=config.cwd,
            keep_alive=config.keep_alive,
        )

    if config.transport == "in_memory":
        if config.in_memory_server is None:
            raise ConfigurationError(
                f"MCP server {config.name!r} transport='in_memory' missing `in_memory_server`."
            )
        return FastMCPTransport(config.in_memory_server)

    raise ConfigurationError(f"Unsupported MCP transport: {config.transport!r}")


def build_fastmcp_client(
    config: MCPServerConfig,
    *,
    resolved_auth: ResolvedAuth | None = None,
    shared_pool: SharedHTTPPool | None = None,
    resolved_env: dict[str, str] | None = None,
    default_timeout_s: float = 60.0,
    default_connect_timeout_s: float = 30.0,
    message_handler: Any = None,
    progress_handler: Any = None,
    log_handler: Any = None,
) -> FastMCPClient[Any]:
    """Build a configured `fastmcp.Client` with MCP 2.0 protocol negotiation and caching."""
    transport = build_transport(
        config,
        resolved_auth=resolved_auth,
        shared_pool=shared_pool,
        resolved_env=resolved_env,
    )

    timeout_s = config.tool_timeout_s if config.tool_timeout_s is not None else default_timeout_s
    init_timeout_s = (
        config.connect_timeout_s
        if config.connect_timeout_s is not None
        else default_connect_timeout_s
    )

    # Legacy SSE transport always speaks legacy protocol mode unless explicitly overridden.
    mode = config.protocol_mode
    if config.transport == "sse" and mode == "auto":
        mode = "legacy"

    return FastMCPClient(
        transport,
        name=config.name,
        timeout=timeout_s,
        init_timeout=init_timeout_s,
        mode=mode,
        cache=config.enable_cache,
        message_handler=message_handler,
        progress_handler=progress_handler,
        log_handler=log_handler,
    )
