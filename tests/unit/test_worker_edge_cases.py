"""Unit tests for worker edge cases: tool-call recovery, compiled isolation, timeout, checkpoint reuse, and structured fallback."""

from __future__ import annotations

import asyncio
import threading
import time
import unittest
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from harness.core.settings import Settings
from harness.state import SubTask, make_file_entry, make_tombstone
from harness.subagents.registry import CompiledSubAgentSpec, SubAgentRegistry, SubAgentSpec
from harness.subagents.worker import patch_dangling_tool_calls, run_worker_subtask
from harness.tools.registry import ToolRegistry


class ReportSchema(BaseModel):
    verdict: str
    score: int


class _FallbackStructuredLLM(BaseChatModel):
    mode: str

    @property
    def _llm_type(self) -> str:
        return "fallback_structured"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _FallbackStructuredLLM:
        del tools, kwargs
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        del schema, kwargs
        mode = self.mode

        class _Extractor:
            async def ainvoke(self, messages: Any) -> Any:
                del messages
                if mode == "fallback_ok":
                    return ReportSchema(verdict="recovered", score=95)
                raise RuntimeError("structured extraction failed")

        return _Extractor()

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        del messages, stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="not valid json"))])

    async def _agenerate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class _CheckpointReuseLLM(BaseChatModel):
    run_number: list[int]
    observed_messages_per_run: list[list[str]]

    @property
    def _llm_type(self) -> str:
        return "checkpoint_reuse"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _CheckpointReuseLLM:
        del tools, kwargs
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        del stop, run_manager, kwargs
        self.observed_messages_per_run.append([f"{m.type}:{m.content}" for m in messages])
        if self.run_number[0] == 1:
            if not any(m.type == "tool" for m in messages):
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "tc_r1",
                                        "name": "write_file",
                                        "args": {"path": "/work/from_run1.txt", "content": "RUN1_DATA"},
                                    }
                                ],
                            )
                        )
                    ]
                )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="RUN1_DONE"))])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="RUN2_DONE"))])

    async def _agenerate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class TestWorkerEdgeCases(unittest.IsolatedAsyncioTestCase):
    def test_patch_dangling_tool_calls_strict_adjacency_and_orphan_removal(self) -> None:
        # 1. Standard dangling tool call is patched right after AIMessage
        basic = patch_dangling_tool_calls(
            [
                AIMessage(content="", tool_calls=[{"id": "tc1", "name": "ls", "args": {}}]),
                HumanMessage(content="follow-up"),
            ]
        )
        self.assertEqual(len(basic), 3)
        self.assertIsInstance(basic[1], ToolMessage)
        self.assertEqual(basic[1].tool_call_id, "tc1")
        self.assertIsInstance(basic[2], HumanMessage)

        # 2. Out-of-order ToolMessage after HumanMessage does not count as adjacent;
        # synthetic ToolMessage is inserted immediately and late orphan is dropped.
        out_of_order = patch_dangling_tool_calls(
            [
                AIMessage(content="", tool_calls=[{"id": "tc_ooo", "name": "ls", "args": {}}]),
                HumanMessage(content="interleaved user msg"),
                ToolMessage(content="late response", tool_call_id="tc_ooo"),
            ]
        )
        self.assertEqual(len(out_of_order), 3)
        self.assertIsInstance(out_of_order[0], AIMessage)
        self.assertIsInstance(out_of_order[1], ToolMessage)
        self.assertEqual(out_of_order[1].tool_call_id, "tc_ooo")
        self.assertIn("interrupted", str(out_of_order[1].content).lower())
        self.assertIsInstance(out_of_order[2], HumanMessage)

        # 3. Valid adjacent partial responses preserve real response and patch only missing one
        partial = patch_dangling_tool_calls(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "a", "name": "ls", "args": {}},
                        {"id": "b", "name": "read_file", "args": {}},
                    ],
                ),
                ToolMessage(content="ok_a", tool_call_id="a"),
                HumanMessage(content="next"),
            ]
        )
        self.assertEqual([m.tool_call_id for m in partial[1:3]], ["a", "b"])
        self.assertEqual(partial[1].content, "ok_a")
        self.assertIn("interrupted", str(partial[2].content).lower())

    async def test_compiled_worker_isolation_strips_forbidden_delta_and_protects_base_files(self) -> None:
        class _CompiledProbeRunnable:
            async def ainvoke(self, inp: dict[str, Any], config: Any = None) -> dict[str, Any]:
                del config
                # Attempt to mutate input dict and emit forbidden /todo.md, tombstone, traversal, and valid file
                if isinstance(inp.get("base_files"), dict):
                    inp["base_files"]["/mutated.txt"] = make_file_entry("bad", writer="compiled")
                return {
                    "final_summary": "compiled finished",
                    "delta": {
                        "/todo.md": make_file_entry("# Hijacked todo", writer="compiled"),
                        "/notes.txt": make_tombstone(writer="compiled"),
                        "../../etc/passwd": make_file_entry("bad", writer="compiled"),
                        "report.md": make_file_entry("valid output", writer="compiled"),
                    },
                }

        reg = SubAgentRegistry(include_defaults=False)
        reg.register(
            CompiledSubAgentSpec(
                name="compiled_probe",
                description="Probes compiled worker isolation.",
                runnable=_CompiledProbeRunnable(),
                input_mapper=lambda t: {"base_files": t["base_files"], "desc": t["description"]},
            )
        )
        caller_base = {"/notes.txt": make_file_entry("hello", writer="orchestrator")}
        task = SubTask(
            task_id="comp_iso_1",
            tool_call_id="tc_comp_1",
            subagent_type="compiled_probe",
            description="Check file isolation",
            context_files=["/notes.txt"],
            output_path="",
            base_files=caller_base,
        )
        res = await run_worker_subtask(task, subagent_registry=reg)
        self.assertEqual(res["status"], "success")
        # Caller's base_files must not be mutated
        self.assertNotIn("/mutated.txt", caller_base)
        # Forbidden /todo.md, tombstones, and traversal paths must be stripped
        self.assertNotIn("/todo.md", res["delta"])
        self.assertNotIn("/notes.txt", res["delta"])
        self.assertEqual(list(res["delta"].keys()), ["/work/comp_iso_1/report.md"])

    async def test_sync_runnable_timeout_stops_background_thread(self) -> None:
        thread_finished = threading.Event()
        cancel_seen = threading.Event()

        class _SlowSyncRunnable:
            def invoke(self, inp: dict[str, Any], config: Any = None) -> dict[str, Any]:
                del inp
                cancel_ev = (config or {}).get("configurable", {}).get("_cancel_event")
                try:
                    time.sleep(0.35)
                    if cancel_ev is not None and cancel_ev.is_set():
                        cancel_seen.set()
                        return {"final_summary": "cancelled"}
                    thread_finished.set()
                    return {"final_summary": "slow done"}
                except TimeoutError:
                    cancel_seen.set()
                    raise

        reg = SubAgentRegistry(include_defaults=False)
        reg.register(
            CompiledSubAgentSpec(
                name="slow_sync",
                description="Slow sync runnable without ainvoke.",
                runnable=_SlowSyncRunnable(),
            )
        )
        settings = Settings(worker_timeout_s=0.08)
        task = SubTask(
            task_id="timeout_1",
            tool_call_id="tc_to_1",
            subagent_type="slow_sync",
            description="Run slow sync job",
            context_files=[],
            output_path="",
            base_files={},
        )
        res = await run_worker_subtask(task, settings=settings, subagent_registry=reg)
        self.assertEqual(res["status"], "timeout")

        await asyncio.sleep(0.45)
        self.assertFalse(thread_finished.is_set())
        self.assertTrue(cancel_seen.is_set())

    async def test_checkpoint_thread_id_reuse_has_no_state_conflict(self) -> None:
        checkpointer = MemorySaver()
        t_reg = ToolRegistry()
        sub_reg = SubAgentRegistry(tool_registry=t_reg, include_defaults=False)
        sub_reg.register(
            SubAgentSpec(
                name="reuse_worker",
                description="Tests task_id reuse on shared checkpointer.",
                system_prompt="Do the task.",
                tools=("write_file",),
            )
        )
        llm = _CheckpointReuseLLM.model_construct(
            run_number=[1],
            observed_messages_per_run=[],
        )

        res1 = await run_worker_subtask(
            SubTask(
                task_id="same_task_id",
                tool_call_id="tc_1",
                subagent_type="reuse_worker",
                description="FIRST_RUN_SECRET_PROMPT",
                context_files=[],
                output_path="",
                base_files={},
            ),
            subagent_registry=sub_reg,
            model_resolver=llm,
            checkpointer=checkpointer,
        )
        self.assertEqual(res1["status"], "success")
        self.assertIn("/work/from_run1.txt", res1["files_changed"])

        llm.run_number[0] = 2
        res2 = await run_worker_subtask(
            SubTask(
                task_id="same_task_id",
                tool_call_id="tc_2",
                subagent_type="reuse_worker",
                description="SECOND_RUN_FRESH_PROMPT",
                context_files=[],
                output_path="",
                base_files={},
            ),
            subagent_registry=sub_reg,
            model_resolver=llm,
            checkpointer=checkpointer,
        )
        self.assertEqual(res2["status"], "success")
        run2_seen = "\n".join(llm.observed_messages_per_run[-1])
        self.assertNotIn("FIRST_RUN_SECRET_PROMPT", run2_seen)
        self.assertNotIn("/work/from_run1.txt", res2["files_changed"])

    async def test_structured_output_fallback_and_none_on_double_failure(self) -> None:
        t_reg = ToolRegistry()
        sub_reg = SubAgentRegistry(tool_registry=t_reg, include_defaults=False)
        sub_reg.register(
            SubAgentSpec(
                name="structured_worker",
                description="Produces ReportSchema.",
                system_prompt="Return a report.",
                tools=("ls",),
                response_format=ReportSchema,
            )
        )

        res_ok = await run_worker_subtask(
            SubTask(
                task_id="struct_ok",
                tool_call_id="tc_s1",
                subagent_type="structured_worker",
                description="Generate report",
                context_files=[],
                output_path="",
                base_files={},
            ),
            subagent_registry=sub_reg,
            model_resolver=_FallbackStructuredLLM.model_construct(mode="fallback_ok"),
        )
        self.assertEqual(res_ok["status"], "success")
        self.assertEqual(res_ok["structured"], {"verdict": "recovered", "score": 95})

        res_fail = await run_worker_subtask(
            SubTask(
                task_id="struct_fail",
                tool_call_id="tc_s2",
                subagent_type="structured_worker",
                description="Generate report",
                context_files=[],
                output_path="",
                base_files={},
            ),
            subagent_registry=sub_reg,
            model_resolver=_FallbackStructuredLLM.model_construct(mode="fallback_fail"),
        )
        self.assertEqual(res_fail["status"], "success")
        self.assertIsNone(res_fail["structured"])


if __name__ == "__main__":
    unittest.main()
