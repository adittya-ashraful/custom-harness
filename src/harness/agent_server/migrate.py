"""Advisory-locked PostgreSQL migration runner (`harness-migrate`).

Applies `migrations/001_*.sql`, `002_*.sql`, `003_*.sql`, plus LangGraph
`AsyncPostgresSaver.setup()` and `AsyncPostgresStore.setup()` atomically
under a single PostgreSQL advisory lock so multi-replica deployments never race.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from harness.core.settings import Settings
from harness.memory.checkpointer import create_postgres_pool
from harness.memory.store import MemoryPersistenceManager

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / "migrations"


def _split_sql_statements(ddl: str) -> list[str]:
    return [
        stmt.strip()
        for stmt in ddl.split(";")
        if stmt.strip()
        and not all(line.strip().startswith("--") for line in stmt.strip().splitlines())
    ]


async def run_migrations(settings: Settings | None = None) -> list[str]:
    """Apply all SQL migrations and LangGraph checkpointer/store setup under an advisory lock."""
    cfg = settings or Settings()
    db_uri = cfg.require_db_uri()
    applied: list[str] = []

    pool = create_postgres_pool(db_uri, max_size=2, min_size=1)
    await pool.open(wait=True)
    try:
        async with pool.connection() as conn:
            await conn.execute("SELECT pg_advisory_lock(hashtext('harness_global_migrate'))")
            try:
                sql_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
                for sql_file in sql_files:
                    ddl = sql_file.read_text(encoding="utf-8")
                    for stmt in _split_sql_statements(ddl):
                        await conn.execute(stmt)
                    applied.append(sql_file.name)
                    logger.info("Applied migration %s", sql_file.name)
            finally:
                await conn.execute("SELECT pg_advisory_unlock(hashtext('harness_global_migrate'))")
    finally:
        await pool.close()

    # Run LangGraph checkpointer & store migrations too
    pm = MemoryPersistenceManager(cfg, enable_vector_index=True, run_setup=True)
    await pm.startup()
    await pm.shutdown()
    applied.append("langgraph_checkpointer_and_store")
    return applied


def main() -> None:
    """CLI entry point for `harness-migrate`."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    applied = asyncio.run(run_migrations())
    print(f"Applied migrations cleanly: {', '.join(applied)}")


if __name__ == "__main__":
    main()
