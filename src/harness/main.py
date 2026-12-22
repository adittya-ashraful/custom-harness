"""Command-line entry point for the Custom AI Harness."""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from collections.abc import Sequence

import uvicorn

from harness.agent_server.metrics import configure_json_logging
from harness.agent_server.migrate import run_migrations
from harness.agent_server.worker import _run_worker_cli
from harness.core.settings import Settings
from harness.orchestrator import OrchestratorAgent


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness",
        description="Custom AI Harness CLI (API server, queue worker, DB migrations, interactive chat).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    api_p = sub.add_parser("api", help="Run the stateless FastAPI AgentServer API plane.")
    api_p.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    api_p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    api_p.add_argument("--reload", action="store_true", help="Enable auto-reload for local development.")

    sub.add_parser("worker", help="Run a horizontally scalable QueueWorker execution container.")

    sub.add_parser(
        "migrate",
        help="Apply advisory-locked PostgreSQL migrations (001-003 + LangGraph setup).",
    )

    chat_p = sub.add_parser("chat", help="Run an interactive or single-turn local OrchestratorAgent chat.")
    chat_p.add_argument(
        "--thread-id",
        default=None,
        help="Persistent thread identifier (auto-generated if omitted).",
    )
    chat_p.add_argument(
        "--user-id",
        default="cli_user",
        help="User identifier for long-term memory isolation (default: cli_user).",
    )
    chat_p.add_argument(
        "-m",
        "--message",
        default=None,
        help="Send a single message and exit instead of entering interactive REPL mode.",
    )
    chat_p.add_argument(
        "--no-mcp",
        action="store_true",
        help="Disable MCP server initialization for this chat session.",
    )
    return parser


async def _run_chat(
    *,
    thread_id: str,
    user_id: str,
    single_message: str | None,
    enable_mcp: bool,
) -> int:
    settings = Settings()
    async with OrchestratorAgent(settings=settings, enable_mcp=enable_mcp) as agent:
        if single_message is not None:
            res = await agent.ainvoke(single_message, thread_id=thread_id, user_id=user_id)
            print(res.response)
            if res.interrupted:
                print(f"\n[Interrupted: {len(res.interrupts)} pending approval(s)]")
            return 0

        print(f"Custom AI Harness Chat (thread={thread_id}, user={user_id}). Type 'exit' to quit.")
        while True:
            try:
                line = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            if line.lower() in {"exit", "quit", ":q"}:
                return 0
            res = await agent.ainvoke(line, thread_id=thread_id, user_id=user_id)
            print(f"\nassistant> {res.response}")
            if res.interrupted:
                print(f"[Interrupted: {len(res.interrupts)} pending approval(s)]")


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch `api`, `worker`, `migrate`, or `chat`."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "api":
        settings = Settings()
        if settings.log_json:
            configure_json_logging()
        uvicorn.run(
            "harness.agent_server.app:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    if args.command == "worker":
        asyncio.run(_run_worker_cli())
        return 0

    if args.command == "migrate":
        applied = asyncio.run(run_migrations())
        print(f"Applied {len(applied)} migration step(s): {', '.join(applied)}")
        return 0

    if args.command == "chat":
        tid = args.thread_id or f"cli_{uuid.uuid4().hex[:10]}"
        return asyncio.run(
            _run_chat(
                thread_id=tid,
                user_id=args.user_id,
                single_message=args.message,
                enable_mcp=not args.no_mcp,
            )
        )

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
