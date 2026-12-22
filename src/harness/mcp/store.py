"""Distributed MCP 2.0 configuration & policy store (PostgreSQL + In-Memory).

Shared between API Server containers and QueueWorker containers so runtime
changes made via `/api/v1/mcp` persist durably and sync across all workers.
"""

from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from harness.agent_server.queue.models import utc_now
from harness.mcp.access import MCPAccessPolicy
from harness.mcp.config import MCPServerConfig

_DDL_PATH = (
    Path(__file__).resolve().parents[3] / "migrations" / "003_mcp_and_server_upgrades.sql"
)

_FALLBACK_MCP_DDL = """
CREATE TABLE IF NOT EXISTS mcp_servers (
    name TEXT PRIMARY KEY,
    config JSONB NOT NULL,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS mcp_agent_policies (
    agent_name TEXT PRIMARY KEY,
    policy JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS mcp_worker_health (
    worker_id TEXT NOT NULL,
    server_name TEXT NOT NULL,
    health JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (worker_id, server_name)
);
"""


def _to_jsonb(value: Any) -> Jsonb:
    safe = json.loads(json.dumps(value, default=str))
    return Jsonb(safe)


def serialize_mcp_server_config(config: MCPServerConfig) -> dict[str, Any]:
    """Serialize `MCPServerConfig` for durable storage (preserving env references, omitting in_memory objects)."""
    data = config.model_dump(mode="python", exclude={"in_memory_server"})
    # Convert tuples -> lists and SecretStr -> plain value ONLY if needed for worker sync
    auth = dict(data.get("auth") or {})
    if config.auth.token is not None:
        auth["token"] = config.auth.token.get_secret_value()
    if config.auth.client_secret is not None:
        auth["client_secret"] = config.auth.client_secret.get_secret_value()
    if config.auth.secret_headers:
        auth["secret_headers"] = {
            k: v.get_secret_value() for k, v in config.auth.secret_headers.items()
        }
    auth["scopes"] = list(config.auth.scopes)
    data["auth"] = auth
    data["args"] = list(config.args)
    data["tags"] = list(config.tags)
    data["require_approval_tools"] = list(config.require_approval_tools)
    data["auto_approve_tools"] = list(config.auto_approve_tools)
    tf = dict(data.get("tool_filter") or {})
    tf["include_tools"] = list(config.tool_filter.include_tools)
    tf["exclude_tools"] = list(config.tool_filter.exclude_tools)
    data["tool_filter"] = tf
    return data


def deserialize_mcp_server_config(raw: dict[str, Any]) -> MCPServerConfig:
    """Reconstruct an `MCPServerConfig` from a stored JSON dictionary."""
    data = dict(raw)
    for tuple_key in ("args", "tags", "require_approval_tools", "auto_approve_tools"):
        if isinstance(data.get(tuple_key), list):
            data[tuple_key] = tuple(data[tuple_key])
    if isinstance(data.get("auth"), dict):
        auth = dict(data["auth"])
        if isinstance(auth.get("scopes"), list):
            auth["scopes"] = tuple(auth["scopes"])
        data["auth"] = auth
    if isinstance(data.get("tool_filter"), dict):
        tf = dict(data["tool_filter"])
        if isinstance(tf.get("include_tools"), list):
            tf["include_tools"] = tuple(tf["include_tools"])
        if isinstance(tf.get("exclude_tools"), list):
            tf["exclude_tools"] = tuple(tf["exclude_tools"])
        data["tool_filter"] = tf
    return MCPServerConfig.model_validate(data)


def serialize_mcp_policy(policy: MCPAccessPolicy) -> dict[str, Any]:
    return {
        "allowed_servers": "*" if policy.allowed_servers == "*" else list(policy.allowed_servers),
        "denied_servers": list(policy.denied_servers),
        "allowed_tools": "*" if policy.allowed_tools == "*" else list(policy.allowed_tools),
        "denied_tools": list(policy.denied_tools),
        "read_only_only": policy.read_only_only,
        "allow_destructive": policy.allow_destructive,
    }


def deserialize_mcp_policy(raw: dict[str, Any]) -> MCPAccessPolicy:
    allowed_servers = raw.get("allowed_servers", ())
    allowed_tools = raw.get("allowed_tools", "*")
    return MCPAccessPolicy(
        allowed_servers="*" if allowed_servers == "*" else tuple(allowed_servers),
        denied_servers=tuple(raw.get("denied_servers") or ()),
        allowed_tools="*" if allowed_tools == "*" else tuple(allowed_tools),
        denied_tools=tuple(raw.get("denied_tools") or ()),
        read_only_only=bool(raw.get("read_only_only", False)),
        allow_destructive=bool(raw.get("allow_destructive", False)),
    )


@dataclass(slots=True)
class StoredMCPServer:
    name: str
    config: MCPServerConfig
    enabled: bool
    updated_at: datetime


class MCPConfigStore(Protocol):
    """Durable store synchronizing MCP server configs, agent policies, and worker health."""

    async def setup(self) -> None:
        ...

    async def upsert_server(self, config: MCPServerConfig) -> None:
        ...

    async def delete_server(self, name: str) -> bool:
        ...

    async def get_server(self, name: str) -> MCPServerConfig | None:
        ...

    async def list_servers(self) -> list[MCPServerConfig]:
        ...

    async def upsert_policy(self, agent_name: str, policy: MCPAccessPolicy) -> None:
        ...

    async def delete_policy(self, agent_name: str) -> bool:
        ...

    async def list_policies(self) -> dict[str, MCPAccessPolicy]:
        ...

    async def upsert_worker_health(
        self,
        *,
        worker_id: str,
        server_name: str,
        health: dict[str, Any],
    ) -> None:
        ...

    async def list_worker_health(
        self,
        *,
        server_name: str | None = None,
    ) -> list[dict[str, Any]]:
        ...


class InMemoryMCPConfigStore:
    """In-memory `MCPConfigStore` shared across API & QueueWorker instances in tests/dev."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._servers: dict[str, MCPServerConfig] = {}
        self._policies: dict[str, MCPAccessPolicy] = {}
        self._worker_health: dict[tuple[str, str], dict[str, Any]] = {}

    async def setup(self) -> None:
        return None

    async def upsert_server(self, config: MCPServerConfig) -> None:
        async with self._lock:
            self._servers[config.name] = config

    async def delete_server(self, name: str) -> bool:
        async with self._lock:
            return self._servers.pop(name, None) is not None

    async def get_server(self, name: str) -> MCPServerConfig | None:
        async with self._lock:
            return self._servers.get(name)

    async def list_servers(self) -> list[MCPServerConfig]:
        async with self._lock:
            return [self._servers[k] for k in sorted(self._servers)]

    async def upsert_policy(self, agent_name: str, policy: MCPAccessPolicy) -> None:
        async with self._lock:
            self._policies[agent_name] = policy

    async def delete_policy(self, agent_name: str) -> bool:
        async with self._lock:
            return self._policies.pop(agent_name, None) is not None

    async def list_policies(self) -> dict[str, MCPAccessPolicy]:
        async with self._lock:
            return dict(self._policies)

    async def upsert_worker_health(
        self,
        *,
        worker_id: str,
        server_name: str,
        health: dict[str, Any],
    ) -> None:
        async with self._lock:
            self._worker_health[(worker_id, server_name)] = {
                "worker_id": worker_id,
                "server_name": server_name,
                "health": copy.deepcopy(health),
                "updated_at": utc_now().isoformat(),
            }

    async def list_worker_health(
        self,
        *,
        server_name: str | None = None,
    ) -> list[dict[str, Any]]:
        async with self._lock:
            items = [
                copy.deepcopy(v)
                for (_, sname), v in self._worker_health.items()
                if server_name is None or sname == server_name
            ]
            items.sort(key=lambda x: (x["server_name"], x["worker_id"]))
            return items


class PostgresMCPConfigStore:
    """PostgreSQL-backed `MCPConfigStore` for multi-pod API + QueueWorker MCP sync."""

    def __init__(self, pool: AsyncConnectionPool[Any]) -> None:
        self._pool = pool

    async def setup(self) -> None:
        ddl = (
            _DDL_PATH.read_text(encoding="utf-8")
            if _DDL_PATH.is_file()
            else _FALLBACK_MCP_DDL
        )
        statements = [
            stmt.strip()
            for stmt in ddl.split(";")
            if stmt.strip()
            and not all(line.strip().startswith("--") for line in stmt.strip().splitlines())
        ]
        async with self._pool.connection() as conn:
            await conn.execute("SELECT pg_advisory_lock(hashtext('harness_mcp_ddl_setup'))")
            try:
                for stmt in statements:
                    await conn.execute(stmt)
            finally:
                await conn.execute("SELECT pg_advisory_unlock(hashtext('harness_mcp_ddl_setup'))")

    async def upsert_server(self, config: MCPServerConfig) -> None:
        if config.transport == "in_memory":
            return  # In-memory test servers cannot be serialized to Postgres
        payload = serialize_mcp_server_config(config)
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO mcp_servers (name, config, enabled, updated_at)
                VALUES (%s, %s, %s, NOW())
                ON CONFLICT (name) DO UPDATE
                SET config = EXCLUDED.config,
                    enabled = EXCLUDED.enabled,
                    updated_at = NOW()
                """,
                (config.name, _to_jsonb(payload), config.enabled),
            )

    async def delete_server(self, name: str) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM mcp_servers WHERE name = %s RETURNING name",
                (name,),
            )
            return await cur.fetchone() is not None

    async def get_server(self, name: str) -> MCPServerConfig | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT config FROM mcp_servers WHERE name = %s",
                (name,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            return deserialize_mcp_server_config(dict(row["config"]))

    async def list_servers(self) -> list[MCPServerConfig]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT config FROM mcp_servers ORDER BY name ASC"
            )
            rows = await cur.fetchall()
            return [deserialize_mcp_server_config(dict(r["config"])) for r in rows]

    async def upsert_policy(self, agent_name: str, policy: MCPAccessPolicy) -> None:
        payload = serialize_mcp_policy(policy)
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO mcp_agent_policies (agent_name, policy, updated_at)
                VALUES (%s, %s, NOW())
                ON CONFLICT (agent_name) DO UPDATE
                SET policy = EXCLUDED.policy,
                    updated_at = NOW()
                """,
                (agent_name, _to_jsonb(payload)),
            )

    async def delete_policy(self, agent_name: str) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM mcp_agent_policies WHERE agent_name = %s RETURNING agent_name",
                (agent_name,),
            )
            return await cur.fetchone() is not None

    async def list_policies(self) -> dict[str, MCPAccessPolicy]:
        async with self._pool.connection() as conn:
            cur = await conn.execute("SELECT agent_name, policy FROM mcp_agent_policies")
            rows = await cur.fetchall()
            return {
                str(r["agent_name"]): deserialize_mcp_policy(dict(r["policy"]))
                for r in rows
            }

    async def upsert_worker_health(
        self,
        *,
        worker_id: str,
        server_name: str,
        health: dict[str, Any],
    ) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO mcp_worker_health (worker_id, server_name, health, updated_at)
                VALUES (%s, %s, %s, NOW())
                ON CONFLICT (worker_id, server_name) DO UPDATE
                SET health = EXCLUDED.health,
                    updated_at = NOW()
                """,
                (worker_id, server_name, _to_jsonb(health)),
            )

    async def list_worker_health(
        self,
        *,
        server_name: str | None = None,
    ) -> list[dict[str, Any]]:
        async with self._pool.connection() as conn:
            if server_name is not None:
                cur = await conn.execute(
                    """
                    SELECT worker_id, server_name, health, updated_at
                    FROM mcp_worker_health
                    WHERE server_name = %s
                    ORDER BY worker_id ASC
                    """,
                    (server_name,),
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT worker_id, server_name, health, updated_at
                    FROM mcp_worker_health
                    ORDER BY server_name ASC, worker_id ASC
                    """
                )
            rows = await cur.fetchall()
            return [
                {
                    "worker_id": str(r["worker_id"]),
                    "server_name": str(r["server_name"]),
                    "health": dict(r.get("health") or {}),
                    "updated_at": r["updated_at"].isoformat() if r.get("updated_at") else None,
                }
                for r in rows
            ]
