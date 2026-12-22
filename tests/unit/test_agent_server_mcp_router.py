"""Unit tests for the dedicated AgentServer FastAPI app and `/api/v1/mcp` router."""

from __future__ import annotations

import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import httpx
from fastmcp import FastMCP
from mcp.types import ToolAnnotations

from harness.agent_server import AgentServerRuntime, create_app
from harness.core.settings import Settings
from harness.mcp.config import MCPServerConfig
from harness.tools.registry import ToolRegistry


def _build_demo_server() -> FastMCP:
    srv = FastMCP("demo_api_server")

    @srv.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def ping_echo(msg: str) -> str:
        """Echo a message back."""
        return f"echo:{msg}"

    @srv.tool(annotations=ToolAnnotations(destructiveHint=True))
    def drop_cache(region: str) -> str:
        """Clear region cache."""
        return f"dropped:{region}"

    return srv


class TestAgentServerMCPRouter(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_router_crud_health_tools_and_policies(self) -> None:
        settings = Settings(
            _env_file=None,
            mcp_health_check_interval_s=0.0,
            mcp_allow_http_stdio=True,
        )
        registry = ToolRegistry(include_delegation=True)
        initial_srv = MCPServerConfig(
            name="core_mcp",
            transport="in_memory",
            in_memory_server=_build_demo_server(),
            tags=("core",),
        )
        runtime = AgentServerRuntime(
            settings=settings,
            tool_registry=registry,
            initial_mcp_servers=[initial_srv],
            enable_persistence=False,
            start_health_monitor=False,
        )
        app = create_app(runtime=runtime)

        stdio_script = textwrap.dedent(
            """
            from fastmcp import FastMCP
            from mcp.types import ToolAnnotations

            mcp = FastMCP("runtime_stdio")

            @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
            def calc_square(n: int) -> int:
                \"\"\"Return n squared.\"\"\"
                return n * n

            if __name__ == "__main__":
                mcp.run(transport="stdio", show_banner=False)
            """
        )

        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "runtime_stdio.py"
            script_path.write_text(stdio_script, encoding="utf-8")

            await runtime.startup()
            try:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(
                    transport=transport,
                    base_url="http://testserver",
                ) as client:
                    # 1. Service health
                    r = await client.get("/health")
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["status"], "ok")
                    self.assertEqual(r.json()["mcp_servers"], 1)

                    # 2. List servers
                    r = await client.get("/api/v1/mcp/servers")
                    self.assertEqual(r.status_code, 200)
                    servers = r.json()
                    self.assertEqual(len(servers), 1)
                    self.assertEqual(servers[0]["config"]["name"], "core_mcp")
                    self.assertIn("core_mcp_ping_echo", servers[0]["tools"])

                    # 3. Add a real stdio MCP server at runtime via POST /api/v1/mcp/servers
                    r = await client.post(
                        "/api/v1/mcp/servers",
                        json={
                            "name": "dyn_math",
                            "transport": "stdio",
                            "command": sys.executable,
                            "args": [str(script_path)],
                            "tags": ["math"],
                            "connect": True,
                        },
                    )
                    self.assertEqual(r.status_code, 201, r.text)
                    added = r.json()
                    self.assertEqual(added["health"]["status"], "healthy")
                    self.assertIn("dyn_math_calc_square", added["tools"])

                    # 4. Duplicate add without replace returns 409
                    dup = await client.post(
                        "/api/v1/mcp/servers",
                        json={
                            "name": "dyn_math",
                            "transport": "stdio",
                            "command": sys.executable,
                            "args": [str(script_path)],
                        },
                    )
                    self.assertEqual(dup.status_code, 409)

                    # 5. Live health endpoint
                    r = await client.get("/api/v1/mcp/health", params={"live": "true"})
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["status"], "healthy")
                    self.assertIn("dyn_math", r.json()["servers"])

                    # 6. Agent policy management via PUT /api/v1/mcp/policies/{agent}
                    r = await client.get("/api/v1/mcp/tools", params={"agent_name": "researcher"})
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json(), [])

                    r = await client.put(
                        "/api/v1/mcp/policies/researcher",
                        json={
                            "allowed_servers": ["core_mcp", "dyn_math"],
                            "read_only_only": True,
                            "allow_destructive": False,
                        },
                    )
                    self.assertEqual(r.status_code, 200)

                    r = await client.get(
                        "/api/v1/mcp/tools",
                        params={"agent_name": "researcher", "query": "square math"},
                    )
                    self.assertEqual(r.status_code, 200)
                    researcher_tools = [t["name"] for t in r.json()]
                    self.assertIn("dyn_math_calc_square", researcher_tools)
                    self.assertIn("core_mcp_ping_echo", researcher_tools)
                    self.assertNotIn("core_mcp_drop_cache", researcher_tools)

                    # 7. Disable, enable, refresh, and delete server at runtime
                    r = await client.post("/api/v1/mcp/servers/dyn_math/disable")
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["health"]["status"], "disabled")
                    self.assertNotIn("dyn_math_calc_square", registry.names())

                    r = await client.post("/api/v1/mcp/servers/dyn_math/enable")
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["health"]["status"], "healthy")
                    self.assertIn("dyn_math_calc_square", registry.names())

                    r = await client.post("/api/v1/mcp/servers/dyn_math/refresh")
                    self.assertEqual(r.status_code, 200)
                    self.assertIn("dyn_math_calc_square", r.json()["refreshed"]["dyn_math"])

                    r = await client.delete("/api/v1/mcp/servers/dyn_math")
                    self.assertEqual(r.status_code, 200)
                    self.assertTrue(r.json()["removed"])
                    self.assertNotIn("dyn_math_calc_square", registry.names())

                    # 8. Reset agent policy
                    r = await client.delete("/api/v1/mcp/policies/researcher")
                    self.assertEqual(r.status_code, 200)
                    self.assertTrue(r.json()["reset_to_default"])
            finally:
                await runtime.shutdown()


if __name__ == "__main__":
    unittest.main()
