"""Short-term (thread-scoped) checkpoint persistence using PostgreSQL or in-memory fallback."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from harness.core.settings import ConfigurationError, Settings


def create_postgres_pool(
    db_uri: str,
    *,
    max_size: int = 10,
    min_size: int = 1,
    max_idle: float = 300.0,
    max_lifetime: float = 1800.0,
) -> AsyncConnectionPool[Any]:
    """Create a Supavisor/PgBouncer-safe `psycopg_pool.AsyncConnectionPool`.

    Configures:
    - `autocommit=True` (required by LangGraph `setup()` migrations).
    - `prepare_threshold=None` (disables server-side prepared statements so
      Supabase Transaction Pooler on port 6543 never raises DuplicatePreparedStatement).
    - `row_factory=dict_row` (required by `AsyncPostgresSaver` and `AsyncPostgresStore`).
    - `check=AsyncConnectionPool.check_connection`, `max_idle`, and `max_lifetime`
      so Supavisor idle disconnects are detected and recycled cleanly.
    - `open=False` so callers explicitly open it inside an async lifespan.
    """
    return AsyncConnectionPool(
        conninfo=db_uri,
        min_size=min_size,
        max_size=max(min_size, max_size),
        max_idle=max_idle,
        max_lifetime=max_lifetime,
        check=AsyncConnectionPool.check_connection,
        open=False,
        kwargs={
            "autocommit": True,
            "prepare_threshold": None,
            "row_factory": dict_row,
        },
    )


def should_use_postgres(settings: Settings) -> bool:
    """Resolve whether PostgreSQL persistence should be used based on `Settings`."""
    if settings.memory_backend == "memory":
        return False
    if settings.memory_backend == "postgres":
        if settings.supabase_db_uri is None:
            raise ConfigurationError(
                "MEMORY_BACKEND='postgres' requires DATABASE_URL or SUPABASE_DB_URI in .env."
            )
        return True
    # "auto": use Postgres whenever a DB URI is configured
    return settings.supabase_db_uri is not None


def build_checkpointer(
    settings: Settings | None = None,
    *,
    pool: AsyncConnectionPool[Any] | None = None,
) -> BaseCheckpointSaver:
    """Build a LangGraph checkpointer (`AsyncPostgresSaver` when Postgres pool is supplied).

    For production Postgres deployments, prefer `MemoryPersistenceManager` which opens
    the shared `AsyncConnectionPool`, calls `await checkpointer.setup()`, and closes
    connections cleanly on shutdown.
    """
    cfg = settings or Settings()
    if pool is not None:
        return AsyncPostgresSaver(pool)
    if should_use_postgres(cfg):
        raise ConfigurationError(
            "An open AsyncConnectionPool is required for AsyncPostgresSaver. "
            "Use MemoryPersistenceManager(settings) as an async context manager."
        )
    return MemorySaver()


get_checkpointer = build_checkpointer
