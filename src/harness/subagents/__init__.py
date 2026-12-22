"""Pre-defined, custom, and compiled sub-agent specifications and worker runner."""

from __future__ import annotations

from harness.subagents.registry import (
    GENERAL_PURPOSE_SPEC,
    CompiledSubAgentSpec,
    RegisteredSubAgent,
    SubAgentRegistry,
    SubAgentSpec,
    coerce_subagent_spec,
    get_subagent_registry,
    load_subagent_prompt,
)
from harness.subagents.researcher import RESEARCHER_SPEC, get_researcher_spec
from harness.subagents.sql_agent import SQL_SUBAGENT_SPEC, build_sql_subagent
from harness.subagents.worker import (
    build_compiled_subagent_input,
    build_worker_graph,
    build_worker_initial_input,
    extract_compiled_subagent_output,
    patch_dangling_tool_calls,
    run_worker_subtask,
)

__all__ = [
    "CompiledSubAgentSpec",
    "GENERAL_PURPOSE_SPEC",
    "RESEARCHER_SPEC",
    "RegisteredSubAgent",
    "SQL_SUBAGENT_SPEC",
    "SubAgentRegistry",
    "SubAgentSpec",
    "build_compiled_subagent_input",
    "build_sql_subagent",
    "build_worker_graph",
    "build_worker_initial_input",
    "coerce_subagent_spec",
    "extract_compiled_subagent_output",
    "get_researcher_spec",
    "get_subagent_registry",
    "load_subagent_prompt",
    "patch_dangling_tool_calls",
    "run_worker_subtask",
]
