"""Unit tests for Phase D: Deep Agents VFS parity, Context/Prompt-Caching, Planning, Smart Memory, and Memory REST API."""

from __future__ import annotations

import json
import unittest
from typing import Any
from unittest.mock import patch

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from harness.agent_server import AgentServerRuntime, create_app
from harness.core.config import RunContext
from harness.core.events import parse_todo_counts
from harness.core.settings import Settings
from harness.filesystem.backend import MemoryVFSSession
from harness.graph import _estimate_messages_tokens, _find_safe_summary_split
from harness.memory.manager import MemoryManager
from harness.orchestrator import OrchestratorAgent
from harness.tools.registry import ToolContext, ToolRegistry


class _PrefixCapturingLLM(BaseChatModel):
    responses: list[AIMessage]
    cursor: list[int]
    captured_calls: list[list[Any]]

    @property
    def _llm_type(self) -> str:
        return "prefix_capturing"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _PrefixCapturingLLM:
        del tools, kwargs
        return _PrefixCapturingLLM.model_construct(
            responses=self.responses,
            cursor=self.cursor,
            captured_calls=self.captured_calls,
        )

    def _generate(self, messages: Any, **kwargs: Any) -> ChatResult:
        del kwargs
        self.captured_calls.append(list(messages))
        idx = self.cursor[0]
        if idx < len(self.responses):
            msg = self.responses[idx]
            self.cursor[0] = idx + 1
        else:
            msg = AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(self, messages: Any, **kwargs: Any) -> ChatResult:
        return self._generate(messages, **kwargs)


class TestPhaseDVFSContextPlanningMemory(unittest.IsolatedAsyncioTestCase):
    async def test_vfs_glob_grep_paginated_read_ls_details_edit_noop_and_recursive_delete(self) -> None:
        reg = ToolRegistry()
        sess = MemoryVFSSession({}, writer="orchestrator")

        await sess.write_file("/src/app.py", "line1\nTODO: fix auth\nline3\nline4\nline5\n")
        await sess.write_file("/src/sub/util.py", "def helper():\n    # todo: optimize\n    return 1\n")
        await sess.write_file("/docs/guide.md", "# Guide\nAuth overview\n")

        # 1. glob recursive `**/*.py`
        glob_out = json.loads(await reg.execute("glob", {"pattern": "**/*.py"}, sess))
        self.assertEqual(glob_out["files"], ["/src/app.py", "/src/sub/util.py"])

        # 2. grep content, files_with_matches, and count modes
        grep_content = json.loads(
            await reg.execute(
                "grep",
                {"pattern": "todo", "glob": "**/*.py", "ignore_case": True, "output_mode": "content"},
                sess,
            )
        )
        self.assertEqual(grep_content["total_matches"], 2)
        self.assertEqual(grep_content["matches"][0]["path"], "/src/app.py")
        self.assertEqual(grep_content["matches"][0]["line"], 2)

        grep_files = json.loads(
            await reg.execute(
                "grep",
                {"pattern": "todo", "ignore_case": True, "output_mode": "files_with_matches"},
                sess,
            )
        )
        self.assertEqual(grep_files["files"], ["/src/app.py", "/src/sub/util.py"])

        grep_count = json.loads(
            await reg.execute(
                "grep",
                {"pattern": "todo", "ignore_case": True, "output_mode": "count"},
                sess,
            )
        )
        self.assertEqual(grep_count["counts"]["/src/app.py"], 1)

        # 3. paginated read_file with offset, limit, line_numbers
        page1 = await reg.execute(
            "read_file",
            {"path": "/src/app.py", "offset": 1, "limit": 2, "line_numbers": True},
            sess,
        )
        self.assertIn("2\tTODO: fix auth", page1)
        self.assertIn("3\tline3", page1)
        self.assertIn("offset=3", page1)

        # 4. ls with details=True includes directories & metadata
        ls_det = json.loads(await reg.execute("ls", {"path": "/", "details": True}, sess))
        paths = [e["path"] for e in ls_det["entries"]]
        self.assertIn("/src", paths)
        self.assertTrue(any(e["path"] == "/src" and e["is_dir"] for e in ls_det["entries"]))
        self.assertTrue(any(e["path"] == "/src/app.py" and e["size"] > 0 for e in ls_det["entries"]))

        # 5. edit_file no-op guard & replacement count
        with self.assertRaises(ValueError):
            await reg.execute("edit_file", {"path": "/src/app.py", "old_text": "line1", "new_text": "line1"}, sess)
        edit_msg = await reg.execute("edit_file", {"path": "/src/app.py", "old_text": "line1", "new_text": "LINE_1"}, sess)
        self.assertIn("1 replacement(s)", edit_msg)

        # 6. recursive delete_file + /todo.md delete emits todo_updated
        emitted: list[tuple[str, dict[str, Any]]] = []
        with patch("harness.filesystem.backend.emit_custom_event", side_effect=lambda n, d: emitted.append((n, d))):
            await sess.write_file("/todo.md", "- [ ] Task 1\n")
            await reg.execute("delete_file", {"path": "/todo.md"}, sess)
            self.assertEqual(emitted[-1][0], "todo_updated")
            self.assertEqual(emitted[-1][1]["total"], 0)

            del_msg = await reg.execute("delete_file", {"path": "/src", "recursive": True}, sess)
            self.assertIn("Deleted 2 files", del_msg)
            self.assertEqual(await sess.ls("/src"), [])

    async def test_soft_tool_output_truncation_guard_and_fenced_todo_parser(self) -> None:
        # 1. Fenced code block checkboxes are ignored by parse_todo_counts
        md = (
            "# Plan\n"
            "- [x] Real done\n"
            "- [ ] Real pending\n"
            "```markdown\n"
            "- [ ] Fake inside fence\n"
            "- [x] Another fake\n"
            "```\n"
            "- [~] Real active\n"
        )
        counts = parse_todo_counts(md)
        self.assertEqual(counts, {"total": 3, "completed": 1, "in_progress": 1, "pending": 1})

        # 2. Soft truncation guard caps oversized tool outputs cleanly
        reg = ToolRegistry()
        sess = MemoryVFSSession({}, writer="orchestrator")
        await sess.write_file("/huge.txt", "A" * 5000)
        cfg = Settings(_env_file=None, max_tool_output_chars=1000)
        out = await reg.execute("read_file", {"path": "/huge.txt"}, sess, ctx=ToolContext(settings=cfg))
        self.assertLess(len(out), 1500)
        self.assertIn("output truncated", out)

    async def test_prompt_caching_stability_token_estimation_summary_archive_and_wrap_up(self) -> None:
        # 1. Token estimation respects usage_metadata and Bengali non-ASCII weight
        ai_with_usage = AIMessage(content="ok", usage_metadata={"input_tokens": 5000, "output_tokens": 100, "total_tokens": 5100})
        self.assertGreaterEqual(_estimate_messages_tokens([ai_with_usage, HumanMessage(content="next")]), 5100)
        bn_tokens = _estimate_messages_tokens([HumanMessage(content="সবসময় বাংলায় উত্তর দাও")])
        self.assertGreater(bn_tokens, 20)

        # 2. Safe split never starts kept history on AIMessage or ToolMessage
        msgs = [
            HumanMessage(content="q1", id="m1"),
            AIMessage(content="a1", id="m2"),
            HumanMessage(content="q2", id="m3"),
            AIMessage(content="a2", id="m4"),
            HumanMessage(content="q3", id="m5"),
        ]
        split_idx = _find_safe_summary_split(msgs, keep_messages=2)
        self.assertIsInstance(msgs[split_idx], HumanMessage)

        # 3. Prompt caching stability (messages[0] byte-identical across turns) + /history/summary_1.md archive + auto-extract
        llm = _PrefixCapturingLLM.model_construct(
            responses=[
                AIMessage(content="A" * 200),
                AIMessage(content="B" * 200),
                AIMessage(content="Final answer!"),
            ],
            cursor=[0],
            captured_calls=[],
        )
        sum_llm = _PrefixCapturingLLM.model_construct(
            responses=[AIMessage(content="Rolling summary text.")],
            cursor=[0],
            captured_calls=[],
        )
        settings = Settings(
            _env_file=None,
            memory_backend="memory",
            memory_embedding_model=None,
            summary_trigger_tokens=50,
            summary_keep_messages=2,
            auto_extract_memories=True,
            mcp_health_check_interval_s=0.0,
        )

        async with OrchestratorAgent(
            settings=settings,
            model_resolver=llm,
            summary_model=sum_llm,
            checkpointer=MemorySaver(),
            store=InMemoryStore(),
            enable_persistence=False,
            enable_mcp=False,
        ) as agent:
            await agent.ainvoke("Always reply in Bengali please " + ("x" * 120), thread_id="t_pc", user_id="u_pc")
            await agent.ainvoke("Turn 2 " + ("y" * 120), thread_id="t_pc", user_id="u_pc")
            res3 = await agent.ainvoke("Turn 3", thread_id="t_pc", user_id="u_pc")

            # Static prefix messages[0] MUST be 100% byte-identical across all turns!
            self.assertGreaterEqual(len(llm.captured_calls), 3)
            self.assertEqual(llm.captured_calls[0][0].content, llm.captured_calls[1][0].content)
            self.assertEqual(llm.captured_calls[1][0].content, llm.captured_calls[2][0].content)
            # Dynamic sections live in messages[1] (separate SystemMessage)
            self.assertIsInstance(llm.captured_calls[2][1], SystemMessage)
            self.assertIn("<conversation_summary>", llm.captured_calls[2][1].content)

            # Compacted history archived in VFS `/history/summary_1.md`
            self.assertIn("/history/summary_1.md", res3.live_files)
            self.assertIn("Rolling summary text.", res3.live_files["/history/summary_1.md"])

            # Auto-extracted preference saved automatically
            user_mems = await agent.memory_manager.list_memories(
                RunContext("t_pc", "u_pc"), scope="user"
            )
            self.assertTrue(any("Always reply in Bengali" in m.content for m in user_mems))

    async def test_memory_cap_enforcement_and_rest_api_crud_and_gdpr_erasure(self) -> None:
        settings = Settings(
            _env_file=None,
            agent_server_backend="memory",
            memory_backend="memory",
            memory_embedding_model=None,
            memory_max_items_per_scope=5,
            mcp_health_check_interval_s=0.0,
        )
        runtime = AgentServerRuntime(
            settings=settings,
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
                # 1. Create 7 memories -> max_items_per_scope=5 automatically caps scope!
                created_ids: list[str] = []
                for i in range(7):
                    r = await client.post(
                        "/api/v1/memories",
                        json={
                            "user_id": "gdpr_user",
                            "content": f"Distinct project note alpha_{i} for module {i}",
                            "scope": "user",
                            "category": "preference" if i == 0 else "fact",
                            "importance": 5 if i == 0 else 2,
                        },
                    )
                    self.assertEqual(r.status_code, 201, r.text)
                    created_ids.append(r.json()["memory"]["memory_id"])

                r_list = await client.get("/api/v1/memories", params={"user_id": "gdpr_user", "scope": "user"})
                self.assertEqual(r_list.status_code, 200)
                self.assertLessEqual(r_list.json()["count"], 5)

                # 2. Search memories
                r_search = await client.post(
                    "/api/v1/memories/search",
                    json={"user_id": "gdpr_user", "query": "alpha_0", "scopes": ["user"]},
                )
                self.assertEqual(r_search.status_code, 200)
                self.assertGreaterEqual(r_search.json()["count"], 1)

                # 3. Update & delete single memory
                target_id = created_ids[0]
                r_upd = await client.put(
                    f"/api/v1/memories/{target_id}",
                    json={"user_id": "gdpr_user", "content": "Updated alpha_0 preference"},
                )
                self.assertEqual(r_upd.status_code, 200)
                self.assertIn("Updated alpha_0", r_upd.json()["memory"]["content"])

                # 4. Also add an agent-scoped memory, then GDPR DELETE /api/v1/memories erases BOTH scopes
                await client.post(
                    "/api/v1/memories",
                    json={
                        "user_id": "gdpr_user",
                        "scope": "agent",
                        "agent_name": "researcher",
                        "content": "Private researcher insight for gdpr_user",
                    },
                )
                r_erase = await client.delete("/api/v1/memories", params={"user_id": "gdpr_user"})
                self.assertEqual(r_erase.status_code, 200)
                self.assertTrue(r_erase.json()["erased"])
                self.assertGreaterEqual(r_erase.json()["deleted_count"], 2)

                r_after = await client.get("/api/v1/memories", params={"user_id": "gdpr_user", "scope": "user"})
                self.assertEqual(r_after.json()["count"], 0)
        finally:
            await runtime.shutdown()


if __name__ == "__main__":
    unittest.main()
