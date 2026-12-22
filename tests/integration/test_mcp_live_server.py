"""Optional live MCP 2.0 integration test against public LangChain docs MCP endpoint."""

from __future__ import annotations

import os
import unittest

from harness.core.settings import Settings
from harness.filesystem.backend import MemoryBackend
from harness.mcp.config import MCPServerConfig
from harness.mcp.manager import MCPManager
from harness.tools.registry import ToolContext, ToolRegistry


@unittest.skipUnless(
    os.getenv("RUN_LIVE_MCP_TESTS") == "1",
    "Set RUN_LIVE_MCP_TESTS=1 to run live remote MCP 2.0 Streamable HTTP tests.",
)
class TestLiveMCPServer(unittest.IsolatedAsyncioTestCase):
    async def test_connect_discover_and_call_public_langchain_docs_mcp(self) -> None:
        registry = ToolRegistry()
        settings = Settings(mcp_health_check_interval_s=0.0)
        docs_cfg = MCPServerConfig(
            name="lc_docs",
            transport="streamable_http",
            url="https://docs.langchain.com/mcp",
            protocol_mode="auto",
        )
        async with MCPManager(
            settings,
            servers=[docs_cfg],
            tool_registry=registry,
            start_health_monitor=False,
        ) as mcp:
            mcp_tools = registry.mcp_tool_names(server_name="lc_docs")
            self.assertTrue(len(mcp_tools) > 0, "Expected at least one discovered tool.")

            health = await mcp.check_server_health("lc_docs")
            self.assertEqual(health.status, "healthy")

            search_tool = next((t for t in mcp_tools if "search" in t), mcp_tools[0])
            session = await MemoryBackend().open_session({})
            outcome = await registry.execute_outcome(
                search_tool,
                {"query": "LangGraph checkpointer"},
                session,
                ctx=ToolContext(settings=settings, mcp_manager=mcp, agent_name="orchestrator"),
            )
            self.assertEqual(outcome.status, "success")
            self.assertTrue(len(outcome.text) > 0)


if __name__ == "__main__":
    unittest.main()
