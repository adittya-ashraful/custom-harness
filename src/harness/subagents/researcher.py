"""Researcher sub-agent specification."""

from __future__ import annotations

from pathlib import Path

from harness.subagents.registry import SubAgentSpec

RESEARCHER_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "prompts" / "subagents" / "researcher.md"
)


def load_researcher_prompt(prompt_path: Path = RESEARCHER_PROMPT_PATH) -> str:
    """Load the researcher system prompt directly from `prompts/subagents/researcher.md`."""
    if not prompt_path.is_file():
        raise FileNotFoundError(
            f"Researcher system prompt file not found: {prompt_path}"
        )
    text = prompt_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Researcher system prompt file is empty: {prompt_path}")
    return text


def get_researcher_spec(
    *,
    tools: tuple[str, ...] = (
        "ls",
        "read_file",
        "write_file",
        "glob",
        "grep",
        "recall_memory",
        "save_memory",
        "web_search",
    ),
    model: str | None = None,
    prompt_path: Path = RESEARCHER_PROMPT_PATH,
) -> SubAgentSpec:
    """Build the pre-defined researcher SubAgentSpec using the prompt in `prompts/`."""
    return SubAgentSpec(
        name="researcher",
        description=(
            "Investigate topics, read and analyze codebase or VFS files, and synthesize "
            "concise, evidence-backed research findings."
        ),
        system_prompt=load_researcher_prompt(prompt_path),
        tools=tools,
        model=model,
    )


RESEARCHER_SPEC = get_researcher_spec()
