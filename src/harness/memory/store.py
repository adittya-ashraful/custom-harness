"""Long-term memory store (AsyncPostgresStore / InMemoryStore) and persistence lifecycle."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

from langchain.embeddings import init_embeddings
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg_pool import AsyncConnectionPool

from harness.core.settings import ConfigurationError, Settings
from harness.memory.checkpointer import create_postgres_pool, should_use_postgres

if TYPE_CHECKING:
    from harness.memory.manager import MemoryManager

logger = logging.getLogger(__name__)


def build_embeddings(settings: Settings) -> Any | None:
    """Instantiate configured LangChain embeddings (defaults to OpenAI text-embedding-3-small)."""
    model_id = (settings.memory_embedding_model or "").strip()
    if not model_id:
        return None

    kwargs: dict[str, Any] = {}
    if model_id.startswith("openai:") and settings.openai_api_key is not None:
        kwargs["api_key"] = settings.openai_api_key.get_secret_value()

    try:
        return init_embeddings(model_id, **kwargs)
    except Exception as exc:
        if settings.memory_backend == "memory":
            logger.warning(
                "Could not initialize embeddings %r in memory mode (%s); falling back to keyword search.",
                model_id,
                exc,
            )
            return None
        raise


def build_store_index_config(
    settings: Settings,
    *,
    embeddings: Any | None = None,
    enable_index: bool = True,
) -> dict[str, Any] | None:
    """Build LangGraph BaseStore vector index config when embeddings are enabled."""
    if not enable_index:
        return None
    emb = embeddings if embeddings is not None else build_embeddings(settings)
    if emb is None:
        return None
    return {
        "embed": emb,
        "dims": settings.memory_embedding_dims,
        "fields": ["content", "tags", "key"],
    }


def build_store(
    settings: Settings | None = None,
    *,
    pool: AsyncConnectionPool[Any] | None = None,
    embeddings: Any | None = None,
    enable_index: bool = True,
) -> BaseStore:
    """Build a LangGraph `BaseStore` (`AsyncPostgresStore` or `InMemoryStore`)."""
    cfg = settings or Settings()
    index_cfg = build_store_index_config(cfg, embeddings=embeddings, enable_index=enable_index)

    if pool is not None:
        return AsyncPostgresStore(pool, index=index_cfg)  # type: ignore[arg-type]
    if should_use_postgres(cfg):
        raise ConfigurationError(
            "An open AsyncConnectionPool is required for AsyncPostgresStore. "
            "Use MemoryPersistenceManager(settings) as an async context manager."
        )
    return InMemoryStore(index=index_cfg)  # type: ignore[arg-type]


_DEFAULT_STORE: BaseStore | None = None


def get_store() -> BaseStore:
    """Return a fallback in-memory store for lightweight synchronous callers."""
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = InMemoryStore()
    return _DEFAULT_STORE


class MemoryPersistenceManager:
    """Owns the shared PostgreSQL pool, `AsyncPostgresSaver`, and `AsyncPostgresStore`.

    Designed for both `async with MemoryPersistenceManager(settings) as pm:` and
    FastAPI `lifespan` (`await pm.startup()` / `await pm.shutdown()`).
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embeddings: Any | None = None,
        enable_vector_index: bool = True,
        run_setup: bool = True,
    ) -> None:
        self._settings = settings or Settings()
        self._embeddings = embeddings
        self._enable_vector_index = enable_vector_index
        self._run_setup = run_setup

        self._pool: AsyncConnectionPool[Any] | None = None
        self._checkpointer: BaseCheckpointSaver | None = None
        self._store: BaseStore | None = None
        self._backend_kind: Literal["postgres", "memory"] = "memory"
        self._vector_enabled: bool = False
        self._ready: bool = False

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def backend_kind(self) -> Literal["postgres", "memory"]:
        return self._backend_kind

    @property
    def vector_enabled(self) -> bool:
        return self._vector_enabled

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def pool(self) -> AsyncConnectionPool[Any] | None:
        return self._pool

    @property
    def checkpointer(self) -> BaseCheckpointSaver:
        if self._checkpointer is None:
            raise RuntimeError("MemoryPersistenceManager is not started. Call startup() first.")
        return self._checkpointer

    @property
    def store(self) -> BaseStore:
        if self._store is None:
            raise RuntimeError("MemoryPersistenceManager is not started. Call startup() first.")
        return self._store

    def create_memory_manager(self) -> MemoryManager:
        """Return a `MemoryManager` bound to this manager's persistent store."""
        from harness.memory.manager import MemoryManager

        return MemoryManager(self.store, settings=self._settings)

    async def startup(self) -> MemoryPersistenceManager:
        """Open connections, instantiate checkpointer & store, and run DB migrations once."""
        if self._ready:
            return self

        use_pg = should_use_postgres(self._settings)
        index_cfg = build_store_index_config(
            self._settings,
            embeddings=self._embeddings,
            enable_index=self._enable_vector_index,
        )

        if use_pg:
            db_uri = self._settings.require_db_uri()
            pool = create_postgres_pool(
                db_uri,
                max_size=self._settings.db_pool_max_size,
            )
            await pool.open(wait=True)
            try:
                saver = AsyncPostgresSaver(pool)
                pg_store = AsyncPostgresStore(pool, index=index_cfg)  # type: ignore[arg-type]
                if self._run_setup:
                    async with pool.connection() as lock_conn:
                        await lock_conn.execute(
                            "SELECT pg_advisory_lock(hashtext('harness_memory_ddl_setup'))"
                        )
                        try:
                            await saver.setup()
                            await pg_store.setup()
                        finally:
                            await lock_conn.execute(
                                "SELECT pg_advisory_unlock(hashtext('harness_memory_ddl_setup'))"
                            )
            except Exception:
                await pool.close()
                raise

            self._pool = pool
            self._checkpointer = saver
            self._store = pg_store
            self._backend_kind = "postgres"
            self._vector_enabled = index_cfg is not None
        else:
            self._pool = None
            self._checkpointer = MemorySaver()
            self._store = InMemoryStore(index=index_cfg)  # type: ignore[arg-type]
            self._backend_kind = "memory"
            self._vector_enabled = index_cfg is not None

        self._ready = True
        return self

    async def shutdown(self) -> None:
        """Close the shared PostgreSQL connection pool cleanly."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
        self._checkpointer = None
        self._store = None
        self._ready = False

    async def __aenter__(self) -> MemoryPersistenceManager:
        return await self.startup()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        await self.shutdown()
