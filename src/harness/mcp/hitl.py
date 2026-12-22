"""Human-in-the-Loop (HITL) approval gate and audit trail for MCP tool calls."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from typing import Any, Literal

from langgraph.types import interrupt

from harness.core.events import emit_custom_event
from harness.mcp.config import MCPHITLMode

HITL_INTERRUPT_TYPE = "mcp_tool_approval"
DecisionAction = Literal["approve", "approve_for_thread", "reject", "edit"]


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """Structured HITL review request emitted before executing a gated MCP tool."""

    server_name: str
    tool_name: str
    upstream_tool_name: str
    args: dict[str, Any]
    annotations: dict[str, Any]
    agent_name: str
    reason: str
    fingerprint: str

    def to_interrupt_payload(self) -> dict[str, Any]:
        """Convert into the JSON-serializable payload passed to LangGraph `interrupt()`."""
        return {
            "type": HITL_INTERRUPT_TYPE,
            "server": self.server_name,
            "tool": self.tool_name,
            "upstream_tool": self.upstream_tool_name,
            "args": dict(self.args),
            "annotations": dict(self.annotations),
            "agent_name": self.agent_name,
            "reason": self.reason,
            "fingerprint": self.fingerprint,
            "allowed_decisions": ["approve", "approve_for_thread", "reject", "edit"],
        }


@dataclass(frozen=True, slots=True)
class ApprovalDecision:
    """Human reviewer decision returned from an interrupt resume or custom handler."""

    action: DecisionAction
    edited_args: dict[str, Any] | None = None
    reason: str = ""
    reviewer: str = "human"


@dataclass(slots=True)
class HITLGateResult:
    """Outcome of passing an MCP tool call through `HITLGate.authorize()`."""

    approved: bool
    effective_args: dict[str, Any]
    rejection_message: str | None = None
    approved_call_record: dict[str, Any] | None = None


ApprovalPredicate = Callable[[ApprovalRequest], bool]
ApprovalHandler = Callable[[ApprovalRequest], Awaitable[ApprovalDecision | dict[str, Any]]]


@dataclass(frozen=True, slots=True)
class HITLPolicy:
    """Policy deciding when an MCP tool call requires human approval before execution."""

    mode: MCPHITLMode = "destructive"
    require_approval_patterns: tuple[str, ...] = ()
    auto_approve_patterns: tuple[str, ...] = ()
    predicate: ApprovalPredicate | None = None
    block_worker_approval_required: bool = True


def compute_call_fingerprint(tool_name: str, args: Mapping[str, Any]) -> str:
    """Compute a stable SHA-256 fingerprint for a `(tool_name, args)` invocation."""
    canonical = json.dumps(
        {"tool": tool_name, "args": dict(args)},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _matches_any(names: list[str], patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(name, pat) for name in names for pat in patterns)


def _is_previously_approved(
    approved_calls: list[dict[str, Any]] | None,
    *,
    tool_name: str,
    fingerprint: str,
) -> bool:
    """Check whether `HarnessState.approved_calls` already authorizes this call."""
    if not approved_calls:
        return False
    for entry in approved_calls:
        if not isinstance(entry, dict):
            continue
        scope = entry.get("scope", "once")
        if scope == "thread" and entry.get("tool") == tool_name:
            return True
        if (
            scope == "once"
            and not entry.get("consumed", False)
            and entry.get("fingerprint") == fingerprint
            and entry.get("tool") == tool_name
        ):
            return True
    return False


def _coerce_decision(raw: ApprovalDecision | dict[str, Any] | str) -> ApprovalDecision:
    """Normalize a LangGraph resume value or handler response into `ApprovalDecision`."""
    if isinstance(raw, ApprovalDecision):
        return raw
    if isinstance(raw, str):
        action = raw.strip().lower()
        if action in ("approve", "approve_for_thread", "reject"):
            return ApprovalDecision(action=action)  # type: ignore[arg-type]
        raise ValueError(f"Unsupported HITL decision string: {raw!r}")
    if isinstance(raw, dict):
        # Support LangChain HITL shape {"decisions": [{"type": "approve", ...}]} as well.
        if "decisions" in raw and isinstance(raw["decisions"], list) and raw["decisions"]:
            raw = dict(raw["decisions"][0])
        raw_action = str(raw.get("action") or raw.get("type") or "").strip().lower()
        if raw_action not in ("approve", "approve_for_thread", "reject", "edit"):
            raise ValueError(
                f"Invalid HITL decision action {raw_action!r}; expected one of "
                "'approve', 'approve_for_thread', 'reject', 'edit'."
            )
        edited = raw.get("edited_args") if "edited_args" in raw else raw.get("args")
        if edited is not None and not isinstance(edited, dict):
            raise ValueError("HITL 'edit' decision requires a dictionary of `edited_args`.")
        return ApprovalDecision(
            action=raw_action,  # type: ignore[arg-type]
            edited_args=dict(edited) if edited is not None else None,
            reason=str(raw.get("reason") or ""),
            reviewer=str(raw.get("reviewer") or "human"),
        )
    raise TypeError(f"Unsupported HITL decision payload type: {type(raw).__name__}")


class HITLGate:
    """Evaluates HITL policies and pauses via LangGraph `interrupt()` or a custom handler."""

    def __init__(
        self,
        *,
        default_policy: HITLPolicy | None = None,
        approval_handler: ApprovalHandler | None = None,
    ) -> None:
        self._default_policy = default_policy or HITLPolicy()
        self._approval_handler = approval_handler

    @property
    def default_policy(self) -> HITLPolicy:
        return self._default_policy

    def set_approval_handler(self, handler: ApprovalHandler | None) -> None:
        """Attach or clear an async approval callback (useful for CLI/tests/API)."""
        self._approval_handler = handler

    def needs_approval(
        self,
        *,
        server_name: str,
        tool_name: str,
        upstream_tool_name: str,
        args: Mapping[str, Any],
        annotations: Mapping[str, Any] | None = None,
        agent_name: str = "orchestrator",
        server_hitl_mode: MCPHITLMode | None = None,
        server_require_patterns: tuple[str, ...] = (),
        server_auto_approve_patterns: tuple[str, ...] = (),
        policy: HITLPolicy | None = None,
    ) -> tuple[bool, str]:
        """Determine whether this MCP tool call requires human approval and why."""
        active_policy = policy or self._default_policy
        mode: MCPHITLMode = server_hitl_mode or active_policy.mode
        ann = dict(annotations or {})
        names = [tool_name]
        if upstream_tool_name and upstream_tool_name != tool_name:
            names.append(upstream_tool_name)

        auto_patterns = (*active_policy.auto_approve_patterns, *server_auto_approve_patterns)
        require_patterns = (*active_policy.require_approval_patterns, *server_require_patterns)

        # Explicit require patterns take precedence over mode defaults.
        if require_patterns and _matches_any(names, require_patterns):
            return True, f"Tool {tool_name!r} matches require_approval pattern."

        if active_policy.predicate is not None:
            probe_req = ApprovalRequest(
                server_name=server_name,
                tool_name=tool_name,
                upstream_tool_name=upstream_tool_name,
                args=dict(args),
                annotations=ann,
                agent_name=agent_name,
                reason="Matched custom HITL predicate.",
                fingerprint=compute_call_fingerprint(tool_name, args),
            )
            if active_policy.predicate(probe_req):
                return True, "Matched custom HITL argument predicate."

        if auto_patterns and _matches_any(names, auto_patterns):
            return False, "Matched auto_approve pattern."

        if mode == "never":
            return False, "HITL mode is 'never'."
        if mode == "always":
            return True, "HITL mode is 'always'."
        if mode == "non_readonly":
            if not bool(ann.get("read_only_hint", False)):
                return True, "Tool is not marked read_only_hint=True (HITL mode='non_readonly')."
            return False, "Tool is read_only_hint=True."
        # Default: mode == "destructive"
        if bool(ann.get("destructive_hint", False)):
            return True, "Tool is marked destructive_hint=True."
        return False, "Tool is non-destructive."

    async def authorize(
        self,
        *,
        server_name: str,
        tool_name: str,
        upstream_tool_name: str,
        args: dict[str, Any],
        annotations: Mapping[str, Any] | None = None,
        agent_name: str = "orchestrator",
        approved_calls: list[dict[str, Any]] | None = None,
        server_hitl_mode: MCPHITLMode | None = None,
        server_require_patterns: tuple[str, ...] = (),
        server_auto_approve_patterns: tuple[str, ...] = (),
        policy: HITLPolicy | None = None,
    ) -> HITLGateResult:
        """Check HITL requirements and obtain approval (or rejection/edit) if required."""
        active_policy = policy or self._default_policy
        required, reason = self.needs_approval(
            server_name=server_name,
            tool_name=tool_name,
            upstream_tool_name=upstream_tool_name,
            args=args,
            annotations=annotations,
            agent_name=agent_name,
            server_hitl_mode=server_hitl_mode,
            server_require_patterns=server_require_patterns,
            server_auto_approve_patterns=server_auto_approve_patterns,
            policy=active_policy,
        )
        if not required:
            return HITLGateResult(approved=True, effective_args=dict(args))

        fingerprint = compute_call_fingerprint(tool_name, args)
        if _is_previously_approved(approved_calls, tool_name=tool_name, fingerprint=fingerprint):
            return HITLGateResult(approved=True, effective_args=dict(args))

        if (
            agent_name != "orchestrator"
            and active_policy.block_worker_approval_required
            and self._approval_handler is None
        ):
            msg = (
                f"MCP tool {tool_name!r} requires human approval ({reason}), "
                f"which cannot be approved autonomously inside sub-agent {agent_name!r}. "
                "Escalate this action to the orchestrator."
            )
            emit_custom_event(
                "mcp_approval_rejected",
                {
                    "server": server_name,
                    "tool": tool_name,
                    "agent_name": agent_name,
                    "reason": msg,
                },
            )
            return HITLGateResult(approved=False, effective_args=dict(args), rejection_message=msg)

        req = ApprovalRequest(
            server_name=server_name,
            tool_name=tool_name,
            upstream_tool_name=upstream_tool_name,
            args=dict(args),
            annotations=dict(annotations or {}),
            agent_name=agent_name,
            reason=reason,
            fingerprint=fingerprint,
        )
        emit_custom_event("mcp_approval_requested", req.to_interrupt_payload())

        if self._approval_handler is not None:
            raw_decision = await self._approval_handler(req)
        else:
            raw_decision = interrupt(req.to_interrupt_payload())

        decision = _coerce_decision(raw_decision)
        now = datetime.now(UTC).isoformat()

        if decision.action == "reject":
            detail = f" Reason: {decision.reason}" if decision.reason else ""
            msg = f"MCP tool call {tool_name!r} was rejected by human reviewer.{detail}"
            emit_custom_event(
                "mcp_approval_rejected",
                {
                    "server": server_name,
                    "tool": tool_name,
                    "agent_name": agent_name,
                    "reviewer": decision.reviewer,
                    "reason": decision.reason,
                },
            )
            return HITLGateResult(approved=False, effective_args=dict(args), rejection_message=msg)

        effective_args = (
            dict(decision.edited_args)
            if decision.action == "edit" and decision.edited_args is not None
            else dict(args)
        )
        effective_fp = compute_call_fingerprint(tool_name, effective_args)
        scope = "thread" if decision.action == "approve_for_thread" else "once"
        record = {
            "tool": tool_name,
            "server": server_name,
            "fingerprint": effective_fp,
            "scope": scope,
            "consumed": scope == "once",
            "action": decision.action,
            "reviewer": decision.reviewer,
            "approved_at": now,
        }
        emit_custom_event("mcp_approval_granted", record)
        return HITLGateResult(
            approved=True,
            effective_args=effective_args,
            approved_call_record=record,
        )
