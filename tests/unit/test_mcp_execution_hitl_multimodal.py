"""Unit tests for unified Native+MCP execution, multimodal results, HITL approval, and worker ACL."""

from __future__ import annotations

import base64
import json
import unittest
from typing import Any, TypedDict

from fastmcp import FastMCP
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from mcp.types import (
    AudioContent,
    CallToolResult,
    ImageContent,
    ResourceLink,
    TextContent,
    ToolAnnotations,
)

from harness.core.config import RunContext
from harness.core.settings import Settings
from harness.core.spawner import execute_orchestrator_tool_calls
from harness.filesystem.backend import MemoryBackend
from harness.mcp.access import make_read_only_mcp_policy
from harness.mcp.config import MCPServerConfig
from harness.mcp.hitl import ApprovalDecision, ApprovalRequest
from harness.mcp.manager import MCPManager
from harness.mcp.results import convert_mcp_call_result
from harness.state import SubTask
from harness.subagents.registry import SubAgentRegistry, SubAgentSpec
from harness.subagents.worker import run_worker_subtask
from harness.tools.registry import ToolContext, ToolRegistry


class _ScriptedModel(BaseChatModel):
    """Minimal fake chat model that replays predetermined AIMessages across bind_tools() clones."""

    responses: list[AIMessage]
    cursor: list[int] = [0]
    bound_tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _ScriptedModel:
        del kwargs
        names = [getattr(t, "name", str(t)) for t in tools]
        return _ScriptedModel.model_construct(
            responses=self.responses,
            cursor=self.cursor,
            bound_tool_names=names,
        )

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        del messages, stop, run_manager, kwargs
        idx = self.cursor[0]
        if idx < len(self.responses):
            msg = self.responses[idx]
            self.cursor[0] = idx + 1
        else:
            msg = AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _build_rich_mcp_server() -> FastMCP:
    srv = FastMCP("rich_server")
    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nFAKEPNG").decode("ascii")

    @srv.tool(annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True))
    def get_metric(name: str) -> dict[str, Any]:
        """Return structured metric data."""
        return {"metric": name, "value": 42}

    @srv.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def capture_chart(title: str) -> CallToolResult:
        """Return multimodal text + PNG image + structured content."""
        return CallToolResult(
            content=[
                TextContent(type="text", text=f"Chart: {title}"),
                ImageContent(type="image", data=png_b64, mimeType="image/png"),
            ],
            structuredContent={"title": title, "format": "png"},
        )

    @srv.tool(annotations=ToolAnnotations(destructiveHint=True))
    def purge_records(target: str) -> str:
        """Destructively purge records in target."""
        return f"purged:{target}"

    @srv.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def fail_gracefully() -> CallToolResult:
        """Return an MCP protocol error (isError=True)."""
        return CallToolResult(
            content=[TextContent(type="text", text="division by zero on server")],
            isError=True,
        )

    return srv


class TestMCPExecutionHITLMultimodalAndWorkers(unittest.IsolatedAsyncioTestCase):
    def test_multimodal_conversion_audio_and_size_guards(self) -> None:
        tiny_b64 = base64.b64encode(b"12345678").decode("ascii")
        big_b64 = base64.b64encode(b"x" * 2048).decode("ascii")

        raw = CallToolResult(
            content=[
                TextContent(type="text", text="Summary"),
                ImageContent(type="image", data=tiny_b64, mimeType="image/png"),
                AudioContent(type="audio", data=tiny_b64, mimeType="audio/wav"),
                ResourceLink(type="resource_link", uri="https://example.com/report.pdf", name="report.pdf", mimeType="application/pdf"),
            ],
            structuredContent={"ok": True},
        )
        converted = convert_mcp_call_result(raw, multimodal_enabled=True, max_inline_bytes=1024)
        self.assertTrue(converted.has_multimodal)
        self.assertEqual(converted.status, "success")
        self.assertEqual(converted.artifact, {"structured_content": {"ok": True}})
        assert isinstance(converted.content, list)
        types = [b["type"] for b in converted.content]
        self.assertEqual(types, ["text", "image", "audio", "file"])

        # Size guard omits oversized inline image safely
        oversized = CallToolResult(
            content=[ImageContent(type="image", data=big_b64, mimeType="image/png")]
        )
        guarded = convert_mcp_call_result(oversized, multimodal_enabled=True, max_inline_bytes=512)
        self.assertFalse(guarded.has_multimodal)
        self.assertIsInstance(guarded.content, str)
        self.assertIn("exceeded inline limit", str(guarded.content))

        # Multimodal disabled downgrades cleanly to text
        text_only = convert_mcp_call_result(raw, multimodal_enabled=False)
        self.assertFalse(text_only.has_multimodal)
        self.assertIsInstance(text_only.content, str)
        self.assertIn("multimodal disabled", str(text_only.content))

    async def test_unified_orchestrator_native_and_mcp_multimodal_and_hitl(self) -> None:
        registry = ToolRegistry(include_delegation=True)
        registry.register_mcp_management_tools()
        settings = Settings(mcp_health_check_interval_s=0.0, mcp_hitl_default_mode="destructive")

        cfg = MCPServerConfig(
            name="ops",
            transport="in_memory",
            in_memory_server=_build_rich_mcp_server(),
        )

        async with MCPManager(
            settings,
            servers=[cfg],
            tool_registry=registry,
            start_health_monitor=False,
        ) as mcp:
            # Orchestrator sees unified native + MCP tools
            orch_tools = registry.get_tools_for_agent("orchestrator", mcp_manager=mcp)
            orch_names = {t.name for t in orch_tools}
            self.assertIn("write_file", orch_names)
            self.assertIn("list_mcp_servers", orch_names)
            self.assertIn("ops_capture_chart", orch_names)
            self.assertIn("ops_purge_records", orch_names)

            session = await MemoryBackend().open_session({})
            ctx = ToolContext(
                run_ctx=RunContext(thread_id="t_orch", user_id="u1"),
                settings=settings,
                mcp_manager=mcp,
                agent_name="orchestrator",
            )

            # 1. Mixed turn: native write_file + MCP multimodal capture_chart + MCP error tool + list_mcp_servers
            msgs, state_update = await execute_orchestrator_tool_calls(
                [
                    {"id": "c1", "name": "write_file", "args": {"path": "/note.txt", "content": "hi"}},
                    {"id": "c2", "name": "ops_capture_chart", "args": {"title": "Revenue"}},
                    {"id": "c3", "name": "ops_fail_gracefully", "args": {}},
                    {"id": "c4", "name": "list_mcp_servers", "args": {"include_tools": True}},
                ],
                session,
                registry=registry,
                ctx=ctx,
            )
            self.assertEqual(len(msgs), 4)
            self.assertIn("/note.txt", state_update["files"])

            # Multimodal ToolMessage preserved intact with image block + structured artifact
            chart_msg: ToolMessage = msgs[1]
            self.assertIsInstance(chart_msg.content, list)
            self.assertEqual([b["type"] for b in chart_msg.content], ["text", "image"])
            self.assertEqual(chart_msg.artifact, {"structured_content": {"title": "Revenue", "format": "png"}})

            # MCP isError=True -> ToolMessage(status="error")
            err_msg: ToolMessage = msgs[2]
            self.assertEqual(err_msg.status, "error")
            self.assertIn("division by zero", str(err_msg.content))

            # Orchestrator inspection tool works seamlessly
            list_payload = json.loads(str(msgs[3].content))
            self.assertEqual(list_payload["servers"][0]["config"]["name"], "ops")

            # 2. HITL Approval Gate: reject, edit, and approve_for_thread caching
            requests_seen: list[ApprovalRequest] = []
            decisions = [
                ApprovalDecision(action="reject", reason="Too risky"),
                ApprovalDecision(action="edit", edited_args={"target": "staging_only"}),
                ApprovalDecision(action="approve_for_thread"),
            ]

            async def handler(req: ApprovalRequest) -> ApprovalDecision:
                requests_seen.append(req)
                return decisions.pop(0)

            mcp.set_approval_handler(handler)

            # Call 1: Rejected -> tool does NOT run
            rej_msgs, _ = await execute_orchestrator_tool_calls(
                [{"id": "h1", "name": "ops_purge_records", "args": {"target": "prod"}}],
                session,
                registry=registry,
                ctx=ctx,
            )
            self.assertEqual(rej_msgs[0].status, "error")
            self.assertIn("rejected by human reviewer", str(rej_msgs[0].content))

            # Call 2: Edited -> runs with human-edited args
            edit_msgs, edit_upd = await execute_orchestrator_tool_calls(
                [{"id": "h2", "name": "ops_purge_records", "args": {"target": "prod"}}],
                session,
                registry=registry,
                ctx=ctx,
            )
            self.assertEqual(edit_msgs[0].status, "success")
            self.assertEqual(edit_msgs[0].content, "purged:staging_only")
            self.assertIn("approved_calls", edit_upd)

            # Call 3: Approve for thread -> subsequent call with approved_calls skips handler!
            app_msgs, app_upd = await execute_orchestrator_tool_calls(
                [{"id": "h3", "name": "ops_purge_records", "args": {"target": "logs"}}],
                session,
                registry=registry,
                ctx=ctx,
            )
            self.assertEqual(app_msgs[0].content, "purged:logs")
            self.assertEqual(len(requests_seen), 3)

            ctx_cached = ToolContext(
                run_ctx=ctx.run_ctx,
                settings=settings,
                mcp_manager=mcp,
                approved_calls=app_upd["approved_calls"],
                agent_name="orchestrator",
            )
            cached_msgs, _ = await execute_orchestrator_tool_calls(
                [{"id": "h4", "name": "ops_purge_records", "args": {"target": "cache"}}],
                session,
                registry=registry,
                ctx=ctx_cached,
            )
            self.assertEqual(cached_msgs[0].content, "purged:cache")
            # Handler was NOT called a 4th time because thread-level approval matched
            self.assertEqual(len(requests_seen), 3)

    async def test_langgraph_interrupt_and_resume_hitl(self) -> None:
        registry = ToolRegistry()
        settings = Settings(mcp_health_check_interval_s=0.0, mcp_hitl_default_mode="destructive")
        cfg = MCPServerConfig(
            name="ops",
            transport="in_memory",
            in_memory_server=_build_rich_mcp_server(),
        )

        async with MCPManager(
            settings,
            servers=[cfg],
            tool_registry=registry,
            start_health_monitor=False,
        ) as mcp:
            class MiniState(TypedDict):
                result: str
                approved_calls: list[dict[str, Any]]

            async def run_node(state: MiniState) -> dict[str, Any]:
                session = await MemoryBackend().open_session({})
                ctx = ToolContext(
                    settings=settings,
                    mcp_manager=mcp,
                    approved_calls=list(state.get("approved_calls") or []),
                    agent_name="orchestrator",
                )
                msgs, upd = await execute_orchestrator_tool_calls(
                    [{"id": "tc1", "name": "ops_purge_records", "args": {"target": "tmp"}}],
                    session,
                    registry=registry,
                    ctx=ctx,
                )
                return {
                    "result": str(msgs[0].content),
                    "approved_calls": upd.get("approved_calls", state.get("approved_calls", [])),
                }

            g = StateGraph(MiniState)
            g.add_node("run", run_node)
            g.add_edge(START, "run")
            g.add_edge("run", END)
            compiled = g.compile(checkpointer=MemorySaver())
            run_cfg = {"configurable": {"thread_id": "hitl_graph_1"}}

            paused = await compiled.ainvoke({"result": "", "approved_calls": []}, config=run_cfg)
            self.assertIn("__interrupt__", paused)
            payload = paused["__interrupt__"][0].value
            self.assertEqual(payload["type"], "mcp_tool_approval")
            self.assertEqual(payload["tool"], "ops_purge_records")

            resumed = await compiled.ainvoke(
                Command(resume={"action": "approve", "reviewer": "ashraful"}),
                config=run_cfg,
            )
            self.assertEqual(resumed["result"], "purged:tmp")
            self.assertEqual(len(resumed["approved_calls"]), 1)

    async def test_worker_subagent_opt_in_and_read_only_mcp_acl(self) -> None:
        registry = ToolRegistry()
        sub_reg = SubAgentRegistry(tool_registry=registry)
        settings = Settings(mcp_health_check_interval_s=0.0)
        cfg = MCPServerConfig(
            name="ops",
            transport="in_memory",
            in_memory_server=_build_rich_mcp_server(),
        )

        # Register a specialized analyst sub-agent with read-only access to `ops`
        sub_reg.register(
            SubAgentSpec(
                name="metrics_analyst",
                description="Reads metrics from ops MCP server.",
                system_prompt="Use available tools to inspect metrics.",
                tools=("ls", "read_file"),
                mcp_policy=make_read_only_mcp_policy(("ops",)),
            )
        )

        async with MCPManager(
            settings,
            servers=[cfg],
            tool_registry=registry,
            start_health_monitor=False,
        ) as mcp:
            # Default researcher gets NO MCP tools
            researcher_spec = sub_reg.require("researcher")
            res_tools = registry.get_tools_for_agent(
                "researcher",
                native_tools=researcher_spec.tools,
                mcp_manager=mcp,
                spec_policy=researcher_spec.mcp_policy,
                spec_servers=researcher_spec.mcp_servers,
                for_worker=True,
            )
            self.assertFalse(any(t.name.startswith("ops_") for t in res_tools))

            # metrics_analyst gets read-only ops tools, NEVER destructive ops_purge_records
            analyst_spec = sub_reg.require("metrics_analyst")
            analyst_tools = registry.get_tools_for_agent(
                "metrics_analyst",
                native_tools=analyst_spec.tools,
                mcp_manager=mcp,
                spec_policy=analyst_spec.mcp_policy,
                spec_servers=analyst_spec.mcp_servers,
                for_worker=True,
            )
            analyst_names = {t.name for t in analyst_tools}
            self.assertIn("ops_get_metric", analyst_names)
            self.assertNotIn("ops_purge_records", analyst_names)

            # Execute worker calling ops_get_metric AND attempting unauthorized ops_purge_records
            fake_llm = _ScriptedModel(
                responses=[
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"id": "w1", "name": "ops_get_metric", "args": {"name": "qps"}},
                            {"id": "w2", "name": "ops_purge_records", "args": {"target": "prod"}},
                        ],
                    ),
                    AIMessage(content="Metric qps fetched; purge blocked as expected."),
                ],
                cursor=[0],
            )
            subtask = SubTask(
                task_id="wk_mcp_1",
                tool_call_id="tc_wk_1",
                subagent_type="metrics_analyst",
                description="Inspect qps metric",
                context_files=[],
                output_path="",
                base_files={},
            )
            result = await run_worker_subtask(
                subtask,
                settings=settings,
                subagent_registry=sub_reg,
                model_resolver=fake_llm,
                mcp_manager=mcp,
            )
            self.assertEqual(result["status"], "success")
            self.assertIn("Metric qps fetched", result["summary"])


if __name__ == "__main__":
    unittest.main()
