"""Unit tests for VFS MemoryBackend, OverlaySession isolation, and planning tools."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from pydantic import ValidationError

from harness.core.config import RunContext
from harness.core.events import parse_todo_counts
from harness.core.paths import PathTraversalError
from harness.filesystem import MemoryBackend, OverlaySession
from harness.state import make_file_entry
from harness.tools import (
    execute_fs_tool,
    execute_write_todos,
    get_planning_tools,
    normalize_todo_markdown,
    write_todos_tool,
)


class TestFilesystemAndPlanning(unittest.IsolatedAsyncioTestCase):
    async def test_memory_backend_and_overlay_restrictions(self) -> None:
        backend = MemoryBackend()
        self.assertEqual(backend.kind, "memory")

        sess = await backend.open_session(RunContext("t1", "u1"), {})
        await sess.write_file("/a.txt", "hello")
        self.assertEqual(await sess.ls(), ["/a.txt"])
        self.assertEqual(await sess.read_file("/a.txt"), "hello")

        overlay = OverlaySession({"/a.txt": make_file_entry("hello")}, task_id="task_01")
        await overlay.write_file("notes.md", "scoped")
        self.assertIn("/work/task_01/notes.md", overlay.delta)

        with self.assertRaises(PathTraversalError):
            await overlay.write_file("/todo.md", "# Hack")

        with self.assertRaises(PermissionError):
            await overlay.delete_file("/a.txt")

    def test_planning_schema_and_todo_counts(self) -> None:
        tools = get_planning_tools()
        self.assertEqual([t.name for t in tools], ["write_todos"])
        self.assertEqual(write_todos_tool.invoke({"content": "- [ ] test"}), "- [ ] test")

        with self.assertRaises(ValidationError):
            write_todos_tool.invoke({"content": ""})

        counts = parse_todo_counts(
            "# Plan\n- [X] Done\n  - [~] Active\n* [~] Also active\n- [ ] Pending\n- plain bullet\n"
        )
        self.assertEqual(counts, {"total": 4, "completed": 1, "in_progress": 2, "pending": 1})

        self.assertEqual(normalize_todo_markdown("- [ ] task 1"), "# Plan\n\n- [ ] task 1\n")
        self.assertEqual(normalize_todo_markdown("# Custom\n- [~] task 1"), "# Custom\n- [~] task 1\n")
        with self.assertRaises(ValueError):
            normalize_todo_markdown("   \n\t ")

    async def test_execute_write_todos_guards_and_events(self) -> None:
        backend = MemoryBackend()
        sess = await backend.open_session(RunContext("t1", "u1"), {})
        emitted: list[tuple[str, dict]] = []

        with patch(
            "harness.filesystem.backend.emit_custom_event",
            side_effect=lambda name, data: emitted.append((name, data)),
        ):
            msg = await execute_write_todos(
                {"content": "- [x] Step 1\n- [~] Step 2\n- [ ] Step 3"},
                sess,
            )
            self.assertEqual(
                msg,
                "Updated /todo.md (1/3 completed, 1 in progress, 1 pending).",
            )
            self.assertEqual(emitted[-1][0], "todo_updated")
            self.assertEqual(emitted[-1][1]["in_progress"], 1)

            for bad_args in ({}, {"content": ""}, {"content": "   \n  "}, {"content": None}):
                with self.assertRaises(ValueError):
                    await execute_write_todos(bad_args, sess)
            self.assertIn("Step 1", await sess.read_file("/todo.md"))

            msg_plan = await execute_write_todos(
                {"content": "  ", "plan": "- [~] Fallback step"},
                sess,
            )
            self.assertEqual(
                msg_plan,
                "Updated /todo.md (0/1 completed, 1 in progress, 0 pending).",
            )

            await execute_fs_tool(
                "edit_file",
                {
                    "path": "/todo.md",
                    "old_text": "- [~] Fallback step",
                    "new_text": "- [x] Fallback step",
                },
                sess,
            )
            self.assertEqual(emitted[-1][0], "todo_updated")
            self.assertEqual(emitted[-1][1]["completed"], 1)
            self.assertEqual(emitted[-1][1]["in_progress"], 0)

            warn_msg = await execute_write_todos({"content": "- Step without checkbox"}, sess)
            self.assertIn("0 checklist items parsed", warn_msg)
            self.assertIn("Warning:", warn_msg)


if __name__ == "__main__":
    unittest.main()
