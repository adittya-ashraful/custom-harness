"""Persistent Short-Term (Checkpointer) and Long-Term (User & Agent) Memory System."""

from __future__ import annotations

from harness.memory.checkpointer import (
    build_checkpointer,
    create_postgres_pool,
    get_checkpointer,
    should_use_postgres,
)
from harness.memory.context import MemoryContextBuilder, inject_memory_into_system_prompt
from harness.memory.manager import MemoryManager
from harness.memory.schemas import (
    ConsolidationReport,
    MemoryCategory,
    MemoryRecord,
    MemoryScope,
    MemorySearchHit,
    MemoryWriteResult,
)
from harness.memory.store import (
    MemoryPersistenceManager,
    build_embeddings,
    build_store,
    build_store_index_config,
    get_store,
)

__all__ = [
    "ConsolidationReport",
    "MemoryCategory",
    "MemoryContextBuilder",
    "MemoryManager",
    "MemoryPersistenceManager",
    "MemoryRecord",
    "MemoryScope",
    "MemorySearchHit",
    "MemoryWriteResult",
    "build_checkpointer",
    "build_embeddings",
    "build_store",
    "build_store_index_config",
    "create_postgres_pool",
    "get_checkpointer",
    "get_store",
    "inject_memory_into_system_prompt",
    "should_use_postgres",
]
