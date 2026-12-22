"""Unit tests for MCPManager lifecycle, multi-server discovery, stdio transport, and health monitoring."""

from __future__ import annotations

import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from fastmcp import FastMCP
from mcp.types import ToolAnnotations

from harness.core.settings import Settings
from harness.mcp.config import MCPServerConfig, MCPToolFilterConfig
from harness.mcp.health import CircuitBreaker, HealthMonitor
from harness.mcp.manager import MCPManager
from harness.tools.registry import ToolRegistry


def _build_math_server() -> FastMCP:
    srv = FastMCP("math_server")

    @srv.tool(annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True))
    def add(a: int, b: int) -> int:
        """Add two integers together."""
        return a + b

    @srv.tool(annotations=ToolAnnotations(destructiveHint=True))
    def reset_counter(scope: str) -> str:
        """Reset a counter destructively."""
        return f"reset:{scope}"

    return srv


def _build_notes_server() -> FastMCP:
    srv = FastMCP("notes_server")

    @srv.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def add(title: str) -> str:
        """Same upstream tool name `add` on a second server to test collision-free namespacing."""
        return f"note:{title}"

    return srv


class TestMCPManagerAndLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_multi_server_discovery_namespacing_and_runtime_crud(self) -> None:
        registry = ToolRegistry()
        settings = Settings(mcp_health_check_interval_s=0.0)

        math_cfg = MCPServerConfig(
            name="math",
            transport="in_memory",
            in_memory_server=_build_math_server(),
            tags=("math",),
        )
        notes_cfg = MCPServerConfig(
            name="notes",
            transport="in_memory",
            in_memory_server=_build_notes_server(),
            tags=("notes",),
        )

        async with MCPManager(
            settings,
            servers=[math_cfg, notes_cfg],
            tool_registry=registry,
            start_health_monitor=False,
        ) as mcp:
            self.assertTrue(mcp.is_started)
            # Both servers exposed `add`, namespaced cleanly without collision
            self.assertIn("math_add", registry.names())
            self.assertIn("math_reset_counter", registry.names())
            self.assertIn("notes_add", registry.names())

            # Native tools remain untouched
            self.assertEqual(registry.require("ls").source, "native")
            self.assertEqual(registry.require("math_add").source, "mcp")
            self.assertEqual(registry.require("math_add").server_name, "math")
            self.assertTrue(registry.require("math_add").mcp_annotations.get("read_only_hint"))
            self.assertTrue(
                registry.require("math_reset_counter").mcp_annotations.get("destructive_hint")
            )

            # Runtime disable removes tools from registry
            disabled_snap = await mcp.disable_server("notes")
            self.assertEqual(disabled_snap.status, "disabled")
            self.assertNotIn("notes_add", registry.names())

            # Runtime enable reconnects and restores tools
            enabled_snap = await mcp.enable_server("notes")
            self.assertEqual(enabled_snap.status, "healthy")
            self.assertIn("notes_add", registry.names())

            # Runtime reload with static filter excludes destructive tools
            filtered_math = math_cfg.model_copy(
                update={"tool_filter": MCPToolFilterConfig(exclude_destructive=True)}
            )
            await mcp.reload_server("math", new_config=filtered_math)
            self.assertIn("math_add", registry.names())
            self.assertNotIn("math_reset_counter", registry.names())

            # Live health probes
            snaps = await mcp.check_all_health()
            self.assertEqual(snaps["math"].status, "healthy")
            self.assertEqual(snaps["notes"].status, "healthy")

            # Runtime remove unregisters tools
            removed = await mcp.remove_server("notes")
            self.assertTrue(removed)
            self.assertNotIn("notes_add", registry.names())
            self.assertFalse(await mcp.remove_server("notes"))

        # After shutdown, all MCP tools are cleaned up from ToolRegistry
        self.assertEqual(registry.mcp_tool_names(), ())

    async def test_real_stdio_subprocess_server_transport(self) -> None:
        script_body = textwrap.dedent(
            """
            from fastmcp import FastMCP
            from mcp.types import ToolAnnotations

            mcp = FastMCP("stdio_demo")

            @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
            def echo_upper(text: str) -> str:
                \"\"\"Return text in uppercase.\"\"\"
                return text.upper()

            if __name__ == "__main__":
                mcp.run(transport="stdio", show_banner=False)
            """
        )
        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "stdio_demo_server.py"
            script_path.write_text(script_body, encoding="utf-8")

            registry = ToolRegistry()
            settings = Settings(mcp_health_check_interval_s=0.0)
            stdio_cfg = MCPServerConfig(
                name="local",
                transport="stdio",
                command=sys.executable,
                args=(str(script_path),),
                keep_alive=True,
            )

            async with MCPManager(
                settings,
                servers=[stdio_cfg],
                tool_registry=registry,
                start_health_monitor=False,
            ) as mcp:
                self.assertIn("local_echo_upper", registry.names())
                from harness.filesystem.backend import MemoryBackend

                session = await MemoryBackend().open_session({})
                res = await registry.execute(
                    "local_echo_upper",
                    {"text": "hello mcp 2"},
                    session,
                )
                self.assertEqual(res, "HELLO MCP 2")
                health = await mcp.check_server_health("local")
                self.assertEqual(health.status, "healthy")

    async def test_graceful_degradation_and_circuit_breaker(self) -> None:
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout_s=0.1)
        self.assertEqual(cb.state, "closed")
        self.assertTrue(cb.allow_request())
        cb.record_failure()
        self.assertEqual(cb.state, "closed")
        cb.record_failure()
        self.assertEqual(cb.state, "open")
        self.assertFalse(cb.allow_request())

        import asyncio

        await asyncio.sleep(0.12)
        self.assertEqual(cb.state, "half_open")
        self.assertTrue(cb.allow_request())
        cb.record_success()
        self.assertEqual(cb.state, "closed")

        # Startup with one unreachable server and one healthy server degrades gracefully
        registry = ToolRegistry()
        settings = Settings(
            mcp_fail_fast=False,
            mcp_connect_timeout_s=2.0,
            mcp_health_check_interval_s=0.0,
        )
        good_cfg = MCPServerConfig(
            name="good",
            transport="in_memory",
            in_memory_server=_build_math_server(),
        )
        bad_cfg = MCPServerConfig(
            name="broken",
            transport="streamable_http",
            url="http://127.0.0.1:1/unreachable-mcp",
            connect_timeout_s=1.0,
        )
        async with MCPManager(
            settings,
            servers=[good_cfg, bad_cfg],
            tool_registry=registry,
            start_health_monitor=False,
        ) as mcp:
            self.assertIn("good_add", registry.names())
            report = mcp.health_report()
            self.assertEqual(report["good"]["status"], "healthy")
            self.assertEqual(report["broken"]["status"], "unhealthy")

            monitor = HealthMonitor(mcp.check_all_health, interval_s=0.0)
            snaps = await monitor.run_once()
            self.assertEqual(snaps["good"].status, "healthy")


if __name__ == "__main__":
    unittest.main()
