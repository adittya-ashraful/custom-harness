"""Stateless API-plane runtime container for the Distributed Agent Server.

The API Server runtime owns client-facing dependencies only:
- `QueueStore` (creates pending runs, reads runs/threads/worker heartbeats)
- `PubSubBroker` (publishes wake/cancel signals, subscribes to run SSE events)
- Read-only `checkpointer` access (`aget_tuple`/`alist` for thread state/history)
- Optional `MCPManager` for `/api/v1/mcp` administration

It NEVER compiles or executes LangGraph agent graphs or calls LLMs; all agent
execution is performed exclusively by separate `QueueWorker` containers.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from harness.agent_server.orchestration.manager import SubtaskOrchestrationManager
from harness.agent_server.pubsub.base import PubSubBroker
from harness.agent_server.pubsub.memory import InMemoryPubSubBroker
from harness.agent_server.pubsub.redis import RedisPubSubBroker
from harness.agent_server.queue.base import QueueStore
from harness.agent_server.queue.memory import InMemoryQueueStore
from harness.agent_server.queue.postgres import PostgresQueueStore
from harness.agent_server.subtasks.store import (
    InMemorySubtaskStore,
    PostgresSubtaskStore,
    SubtaskStore,
)
from harness.core.settings import ConfigurationError, Settings
from harness.mcp.config import MCPServerConfig
from harness.mcp.manager import MCPManager
from harness.mcp.store import (
    InMemoryMCPConfigStore,
    MCPConfigStore,
    PostgresMCPConfigStore,
)
from harness.memory.manager import MemoryManager
from harness.memory.store import MemoryPersistenceManager
from harness.subagents.registry import SubAgentRegistry
from harness.tools.registry import ToolRegistry


def _should_use_postgres_redis(settings: Settings) -> bool:
    if settings.agent_server_backend == "memory":
        return False
    if settings.agent_server_backend == "postgres_redis":
        if settings.supabase_db_uri is None:
            raise ConfigurationError(
                "AGENT_SERVER_BACKEND='postgres_redis' requires DATABASE_URL or SUPABASE_DB_URI."
            )
        if settings.redis_url is None:
            raise ConfigurationError(
                "AGENT_SERVER_BACKEND='postgres_redis' requires REDIS_URL."
            )
        return True
    return settings.supabase_db_uri is not None and settings.redis_url is not None


class AgentServerRuntime:
    """Owns stateless API-plane singletons for FastAPI lifespan management."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        tool_registry: ToolRegistry | None = None,
        subagent_registry: SubAgentRegistry | None = None,
        persistence: MemoryPersistenceManager | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        store: BaseStore | None = None,
        queue_store: QueueStore | None = None,
        subtask_store: SubtaskStore | None = None,
        pubsub_broker: PubSubBroker | None = None,
        mcp_config_store: MCPConfigStore | None = None,
        mcp_manager: MCPManager | None = None,
        initial_mcp_servers: Iterable[MCPServerConfig] | None = None,
        enable_persistence: bool | None = None,
        enable_mcp: bool = True,
        start_health_monitor: bool = True,
    ) -> None:
        self.settings = settings or Settings()
        self.tool_registry = tool_registry or ToolRegistry(include_delegation=True)
        self.tool_registry.register_mcp_management_tools()
        self.subagent_registry = subagent_registry or SubAgentRegistry(
            tool_registry=self.tool_registry
        )

        self.persistence = persistence
        self._owns_persistence = persistence is None
        self._custom_checkpointer = checkpointer
        if enable_persistence is None:
            self._enable_persistence = (
                persistence is not None or _should_use_postgres_redis(self.settings)
            )
        else:
            self._enable_persistence = enable_persistence or (persistence is not None)

        self._queue_store = queue_store
        self._owns_queue_store = queue_store is None
        self._subtask_store = subtask_store
        self._owns_subtask_store = subtask_store is None
        self._orchestration_manager: SubtaskOrchestrationManager | None = None
        self._pubsub_broker = pubsub_broker
        self._owns_broker = pubsub_broker is None

        self._initial_mcp_servers = list(initial_mcp_servers or [])
        self._enable_mcp = enable_mcp or (mcp_manager is not None)
        self._start_health_monitor = start_health_monitor
        self._mcp_config_store = mcp_config_store
        self._mcp_manager = mcp_manager
        self._owns_mcp = mcp_manager is None

        self._checkpointer: BaseCheckpointSaver | None = checkpointer
        self._store: BaseStore | None = store
        self._memory_manager: MemoryManager | None = None
        self._assistant_registry: Any | None = None
        self._started = False

    @property
    def queue_store(self) -> QueueStore:
        if self._queue_store is None:
            self._queue_store = InMemoryQueueStore()
        return self._queue_store

    @property
    def subtask_store(self) -> SubtaskStore:
        if self._subtask_store is None:
            self._subtask_store = InMemorySubtaskStore()
        return self._subtask_store

    @property
    def orchestration_manager(self) -> SubtaskOrchestrationManager:
        if self._orchestration_manager is None:
            self._orchestration_manager = SubtaskOrchestrationManager(
                queue_store=self.queue_store,
                subtask_store=self.subtask_store,
                pubsub_broker=self.pubsub_broker,
            )
        return self._orchestration_manager

    @property
    def pubsub_broker(self) -> PubSubBroker:
        if self._pubsub_broker is None:
            self._pubsub_broker = InMemoryPubSubBroker(
                resumable_ttl_s=self.settings.resumable_stream_ttl_seconds
            )
        return self._pubsub_broker

    @property
    def checkpointer(self) -> BaseCheckpointSaver | None:
        if self._checkpointer is not None:
            return self._checkpointer
        if self.persistence is not None and self.persistence.is_ready:
            return self.persistence.checkpointer
        return None

    @property
    def store(self) -> BaseStore:
        if self._store is not None:
            return self._store
        if self.persistence is not None and self.persistence.is_ready:
            return self.persistence.store
        self._store = InMemoryStore()
        return self._store

    @property
    def memory_manager(self) -> MemoryManager:
        if self._memory_manager is None:
            self._memory_manager = MemoryManager(self.store, settings=self.settings)
        return self._memory_manager

    @property
    def assistant_registry(self) -> Any:
        if self._assistant_registry is None:
            from harness.agent_server.routers.assistants import AssistantRegistry

            self._assistant_registry = AssistantRegistry()
        return self._assistant_registry

    @property
    def mcp_config_store(self) -> MCPConfigStore:
        if self._mcp_config_store is None:
            self._mcp_config_store = InMemoryMCPConfigStore()
        return self._mcp_config_store

    @property
    def mcp_manager(self) -> MCPManager:
        if self._mcp_manager is None:
            token_store = (
                self.persistence.store
                if self.persistence is not None and self.persistence.is_ready
                else None
            )
            self._mcp_manager = MCPManager(
                self.settings,
                servers=self._initial_mcp_servers,
                tool_registry=self.tool_registry,
                token_store=token_store,
                start_health_monitor=self._start_health_monitor,
            )
        return self._mcp_manager

    @property
    def is_started(self) -> bool:
        return self._started

    async def startup(self) -> AgentServerRuntime:
        """Start Postgres pool (if configured), QueueStore, PubSubBroker, and optional MCP."""
        if self._started:
            return self

        if self._enable_persistence:
            if self.persistence is None:
                self.persistence = MemoryPersistenceManager(
                    self.settings,
                    enable_vector_index=False,
                )
            if not self.persistence.is_ready:
                await self.persistence.startup()
            if self._checkpointer is None:
                self._checkpointer = self.persistence.checkpointer
        elif self._checkpointer is None:
            self._checkpointer = MemorySaver()

        if self._queue_store is None:
            if self.persistence is not None and self.persistence.pool is not None:
                self._queue_store = PostgresQueueStore(self.persistence.pool)
            else:
                self._queue_store = InMemoryQueueStore()
        await self._queue_store.setup()

        if self._subtask_store is None:
            if self.persistence is not None and self.persistence.pool is not None:
                self._subtask_store = PostgresSubtaskStore(self.persistence.pool)
            else:
                self._subtask_store = InMemorySubtaskStore()
        await self._subtask_store.setup()

        if self._pubsub_broker is None:
            if (
                self.settings.redis_url is not None
                and self.settings.agent_server_backend != "memory"
            ):
                self._pubsub_broker = RedisPubSubBroker(
                    self.settings.redis_url.get_secret_value(),
                    resumable_ttl_s=self.settings.resumable_stream_ttl_seconds,
                )
            else:
                self._pubsub_broker = InMemoryPubSubBroker(
                    resumable_ttl_s=self.settings.resumable_stream_ttl_seconds
                )

        self._orchestration_manager = SubtaskOrchestrationManager(
            queue_store=self._queue_store,
            subtask_store=self._subtask_store,
            pubsub_broker=self._pubsub_broker,
        )

        if self._mcp_config_store is None:
            if self.persistence is not None and self.persistence.pool is not None:
                self._mcp_config_store = PostgresMCPConfigStore(self.persistence.pool)
            else:
                self._mcp_config_store = InMemoryMCPConfigStore()
        await self._mcp_config_store.setup()

        if self._enable_mcp:
            await self.mcp_manager.startup()
            # Hydrate persisted MCP servers and policies on startup
            for srv_cfg in await self._mcp_config_store.list_servers():
                if srv_cfg.name not in self.mcp_manager._connections:
                    try:
                        await self.mcp_manager.add_server(srv_cfg, connect=srv_cfg.enabled, replace=True)
                    except Exception:
                        pass
            for agent_name, pol in (await self._mcp_config_store.list_policies()).items():
                self.mcp_manager.set_agent_policy(agent_name, pol)

        self._started = True
        return self

    async def shutdown(self) -> None:
        """Cleanly shut down API-plane connections without touching worker execution state."""
        if self._owns_mcp and self._mcp_manager is not None:
            await self._mcp_manager.shutdown()
        if self._owns_broker and self._pubsub_broker is not None:
            await self._pubsub_broker.close()
        if self._owns_persistence and self.persistence is not None and self.persistence.is_ready:
            await self.persistence.shutdown()
        self._started = False

    async def __aenter__(self) -> AgentServerRuntime:
        return await self.startup()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        await self.shutdown()
