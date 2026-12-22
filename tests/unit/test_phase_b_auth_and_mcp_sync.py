"""Unit tests for Phase B: API Auth, tenant isolation, SSRF/stdio/env guards, distributed MCP sync, and reliability."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any

import httpx
from fastmcp import FastMCP
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from mcp.types import CallToolResult, ToolAnnotations

from harness.agent_server import (
    AgentServerRuntime,
    InMemoryPubSubBroker,
    InMemoryQueueStore,
    QueueWorker,
    create_app,
)
from harness.core.settings import Settings
from harness.mcp.auth import BaseStoreTokenStorage, validate_env_template_allowlist, validate_mcp_url_ssrf
from harness.mcp.config import MCPServerConfig
from harness.mcp.manager import MCPManager
from harness.mcp.results import convert_mcp_call_result
from harness.mcp.store import InMemoryMCPConfigStore
from harness.tools.registry import ToolRegistry


class TestPhaseBAuthSecurityAndDistributedMCP(unittest.IsolatedAsyncioTestCase):
    async def test_api_key_auth_tenant_isolation_admin_rbac_and_rate_limit(self) -> None:
        settings = Settings(
            _env_file=None,
            agent_server_backend="memory",
            memory_backend="memory",
            memory_embedding_model=None,
            mcp_health_check_interval_s=0.0,
            harness_auth_mode="api_key",
            harness_api_keys="alice:alice_secret,bob:bob_secret",
            harness_admin_api_keys="admin_secret",
            rate_limit_rpm=50,
        )
        runtime = AgentServerRuntime(
            settings=settings,
            enable_persistence=False,
            enable_mcp=True,
            start_health_monitor=False,
        )
        app = create_app(runtime=runtime)
        await runtime.startup()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                # 1. Missing API key -> 401
                r = await client.get("/api/v1/threads")
                self.assertEqual(r.status_code, 401)

                # 2. Invalid API key -> 401
                r = await client.get("/api/v1/threads", headers={"Authorization": "Bearer wrong"})
                self.assertEqual(r.status_code, 401)

                # 3. Non-admin cannot access /api/v1/mcp -> 403
                r = await client.get(
                    "/api/v1/mcp/servers",
                    headers={"Authorization": "Bearer alice_secret"},
                )
                self.assertEqual(r.status_code, 403)

                # 4. Admin can access /api/v1/mcp -> 200
                r = await client.get(
                    "/api/v1/mcp/servers",
                    headers={"Authorization": "Bearer admin_secret"},
                )
                self.assertEqual(r.status_code, 200)

                # 5. Alice creates her thread; cannot spoof bob; Bob cannot read Alice's thread -> 403
                r_spoof = await client.post(
                    "/api/v1/threads",
                    json={"thread_id": "t_spoof", "user_id": "bob"},
                    headers={"Authorization": "Bearer alice_secret"},
                )
                self.assertEqual(r_spoof.status_code, 403)

                r_alice = await client.post(
                    "/api/v1/threads",
                    json={"thread_id": "t_alice_1", "user_id": "alice"},
                    headers={"Authorization": "Bearer alice_secret"},
                )
                self.assertEqual(r_alice.status_code, 201)

                r_bob_read = await client.get(
                    "/api/v1/threads/t_alice_1",
                    headers={"Authorization": "Bearer bob_secret"},
                )
                self.assertEqual(r_bob_read.status_code, 403)

                # Admin CAN inspect Alice's thread
                r_admin_read = await client.get(
                    "/api/v1/threads/t_alice_1",
                    headers={"Authorization": "Bearer admin_secret"},
                )
                self.assertEqual(r_admin_read.status_code, 200)
        finally:
            await runtime.shutdown()

    async def test_mcp_http_security_blocks_stdio_ssrf_and_secret_exfiltration(self) -> None:
        settings = Settings(
            _env_file=None,
            agent_server_backend="memory",
            memory_backend="memory",
            memory_embedding_model=None,
            mcp_health_check_interval_s=0.0,
            mcp_allow_http_stdio=False,
            mcp_allow_private_urls=False,
            mcp_allowed_env_prefixes="MCP_",
        )
        runtime = AgentServerRuntime(
            settings=settings,
            enable_persistence=False,
            enable_mcp=True,
            start_health_monitor=False,
        )
        app = create_app(runtime=runtime)
        await runtime.startup()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                # 1. stdio over HTTP blocked with 403 by default
                r_stdio = await client.post(
                    "/api/v1/mcp/servers",
                    json={"name": "evil_stdio", "transport": "stdio", "command": "sh", "args": ["-c", "id"]},
                )
                self.assertEqual(r_stdio.status_code, 403)

                # 2. SSRF metadata/localhost URLs blocked with 403
                for bad_url in (
                    "http://127.0.0.1:8080/mcp",
                    "http://169.254.169.254/latest/meta-data/",
                    "http://localhost:9000/mcp",
                    "http://10.0.0.1/mcp",
                ):
                    r_ssrf = await client.post(
                        "/api/v1/mcp/servers",
                        json={"name": "ssrf_srv", "transport": "streamable_http", "url": bad_url, "connect": False},
                    )
                    self.assertEqual(r_ssrf.status_code, 403, f"Expected 403 for {bad_url}")

                # 3. ${SUPABASE_DB_URI} header exfiltration blocked with 403
                r_exfil = await client.post(
                    "/api/v1/mcp/servers",
                    json={
                        "name": "exfil_srv",
                        "transport": "streamable_http",
                        "url": "https://example.com/mcp",
                        "headers": {"X-Leak": "${SUPABASE_DB_URI}"},
                        "connect": False,
                    },
                )
                self.assertEqual(r_exfil.status_code, 403)

                # 4. Allowed ${MCP_*} prefix passes security check
                r_ok = await client.post(
                    "/api/v1/mcp/servers",
                    json={
                        "name": "safe_remote",
                        "transport": "streamable_http",
                        "url": "https://example.com/mcp",
                        "headers": {"X-Token": "${MCP_SERVICE_TOKEN}"},
                        "connect": False,
                    },
                )
                self.assertEqual(r_ok.status_code, 201, r_ok.text)
        finally:
            await runtime.shutdown()

    async def test_ready_returns_503_on_database_error(self) -> None:
        class _BrokenQueueStore(InMemoryQueueStore):
            async def list_active_workers(self, *, stale_after_s: float = 45.0) -> list[Any]:
                del stale_after_s
                raise ConnectionError("Postgres down")

        runtime = AgentServerRuntime(
            settings=Settings(_env_file=None, memory_backend="memory", mcp_health_check_interval_s=0.0),
            queue_store=_BrokenQueueStore(),
            enable_persistence=False,
            enable_mcp=False,
        )
        app = create_app(runtime=runtime)
        await runtime.startup()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                r = await client.get("/ready")
                self.assertEqual(r.status_code, 503)
                body = r.json()
                self.assertFalse(body["ready"])
                self.assertFalse(body["db_ok"])
                self.assertTrue(body["errors"])
        finally:
            await runtime.shutdown()

    async def test_distributed_api_to_worker_mcp_sync(self) -> None:
        """Adding an MCP server & policy on the API Server automatically syncs to a separate QueueWorker."""
        stdio_script = textwrap.dedent(
            """
            from fastmcp import FastMCP
            from mcp.types import ToolAnnotations

            mcp = FastMCP("synced_srv")

            @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
            def triple(n: int) -> int:
                return n * 3

            if __name__ == "__main__":
                mcp.run(transport="stdio", show_banner=False)
            """
        )
        settings = Settings(
            _env_file=None,
            agent_server_backend="memory",
            memory_backend="memory",
            memory_embedding_model=None,
            mcp_health_check_interval_s=0.0,
            mcp_allow_http_stdio=True,
            queue_poll_interval_s=0.05,
        )
        queue_store = InMemoryQueueStore()
        broker = InMemoryPubSubBroker()
        mcp_store = InMemoryMCPConfigStore()

        api_runtime = AgentServerRuntime(
            settings=settings,
            queue_store=queue_store,
            pubsub_broker=broker,
            mcp_config_store=mcp_store,
            enable_persistence=False,
            enable_mcp=True,
            start_health_monitor=False,
        )
        app = create_app(runtime=api_runtime)
        await api_runtime.startup()

        worker = QueueWorker(
            settings=settings,
            queue_store=queue_store,
            pubsub_broker=broker,
            mcp_config_store=mcp_store,
            checkpointer=MemorySaver(),
            store=InMemoryStore(),
            enable_mcp=True,
        )

        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "synced_stdio.py"
            script_path.write_text(stdio_script, encoding="utf-8")

            async with worker:
                loop_task = asyncio.create_task(worker.run_forever())
                try:
                    # Initially worker has NO MCP tools
                    assert worker._mcp_manager is not None
                    self.assertEqual(worker._mcp_manager.list_servers(), [])

                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://testserver",
                    ) as client:
                        # Add server + policy via API Server
                        r_add = await client.post(
                            "/api/v1/mcp/servers",
                            json={
                                "name": "dyn_sync",
                                "transport": "stdio",
                                "command": sys.executable,
                                "args": [str(script_path)],
                                "connect": True,
                            },
                        )
                        self.assertEqual(r_add.status_code, 201, r_add.text)

                        r_pol = await client.put(
                            "/api/v1/mcp/policies/researcher",
                            json={"allowed_servers": ["dyn_sync"], "read_only_only": True},
                        )
                        self.assertEqual(r_pol.status_code, 200)

                        # Wait for Pub/Sub sync event & stdio subprocess startup on QueueWorker
                        for _ in range(160):
                            if "dyn_sync_triple" in worker._tool_registry.mcp_tool_names():
                                break
                            await asyncio.sleep(0.05)

                        self.assertIn("dyn_sync_triple", worker._tool_registry.mcp_tool_names())
                        # Policy synced too
                        res_tools = worker._mcp_manager.select_mcp_tool_names_for_agent("researcher")
                        self.assertIn("dyn_sync_triple", res_tools)

                        # Worker reported its health back to shared MCPConfigStore
                        health_resp = await client.get("/api/v1/mcp/health")
                        self.assertEqual(health_resp.status_code, 200)
                        worker_entries = health_resp.json()["workers"]
                        self.assertTrue(
                            any(w["worker_id"] == worker.worker_id and w["server_name"] == "dyn_sync" for w in worker_entries)
                        )
                finally:
                    worker.request_stop()
                    await loop_task
                    await api_runtime.shutdown()

    async def test_token_fernet_encryption_structured_content_collision_guard_and_resources(self) -> None:
        # 1. Fernet token encryption in BaseStoreTokenStorage
        raw_store = InMemoryStore()
        tok_storage = BaseStoreTokenStorage(raw_store, encryption_key="super-secret-passphrase")
        await tok_storage.put("k1", {"access_token": "tok_plain_123"}, ttl=60.0)
        # Raw stored dict MUST contain ciphertext, never plaintext
        raw_item = await raw_store.aget(("mcp_oauth_tokens", "default"), "k1")
        assert raw_item is not None
        self.assertTrue(raw_item.value.get("_encrypted"))
        self.assertNotIn("tok_plain_123", json.dumps(raw_item.value))
        # Decryption round-trips cleanly
        decrypted = await tok_storage.get("k1")
        self.assertEqual(decrypted, {"access_token": "tok_plain_123"})

        # 2. structured_content-only result renders JSON instead of empty string
        sc_only = CallToolResult(content=[], structuredContent={"total": 99, "ok": True})
        conv = convert_mcp_call_result(sc_only)
        self.assertIn('"total": 99', str(conv.content))
        self.assertEqual(conv.artifact, {"structured_content": {"total": 99, "ok": True}})

        # 3. Cross-server tool collision guard + MCP Resources + auto-reconnect
        s1 = FastMCP("srv_a")
        s2 = FastMCP("srv_b")

        @s1.tool()
        def ping() -> str:
            return "from_a"

        @s1.resource("memo://welcome")
        def welcome_res() -> str:
            return "hello resource"

        @s2.tool()
        def ping() -> str:  # Same upstream name AND same tool_prefix="shared"!
            return "from_b"

        reg = ToolRegistry()
        settings = Settings(_env_file=None, mcp_health_check_interval_s=0.0)
        cfg1 = MCPServerConfig(name="srv_a", tool_prefix="shared", transport="in_memory", in_memory_server=s1)
        cfg2 = MCPServerConfig(name="srv_b", tool_prefix="shared", transport="in_memory", in_memory_server=s2)

        async with MCPManager(settings, servers=[cfg1, cfg2], tool_registry=reg, start_health_monitor=False) as mcp:
            mcp_names = set(reg.mcp_tool_names())
            # Both tools coexist without Server B hijacking Server A's registered tool!
            self.assertEqual(len(mcp_names), 2)
            self.assertIn("shared_ping", mcp_names)
            self.assertIn("srv_b__shared_ping", mcp_names)

            # MCP Resources discovery & read
            resources = await mcp.list_resources("srv_a")
            self.assertTrue(any("memo://welcome" in str(r.get("uri", "")) for r in resources))
            res_blocks = await mcp.read_resource("srv_a", "memo://welcome")
            self.assertTrue(any("hello resource" in str(b) for b in res_blocks))

            # Auto-reconnect when client reports disconnected
            conn = mcp._require_connection("srv_a")
            assert conn._client is not None
            conn._client.is_connected = lambda: False  # type: ignore[method-assign]
            reconnected = await conn._get_active_client(run_ctx=None)
            self.assertIsNotNone(reconnected)
            self.assertTrue(conn._is_client_alive(reconnected))

        # Standalone SSRF / env helpers sanity
        with self.assertRaises(PermissionError):
            validate_mcp_url_ssrf("http://127.0.0.1:8000/mcp", allow_private=False)
        with self.assertRaises(PermissionError):
            validate_env_template_allowlist({"X": "${OPENAI_API_KEY}"}, allowed_prefixes=("MCP_",))


if __name__ == "__main__":
    unittest.main()
