"""Reusable turn runner shared by the interactive REPL and one-shot `run`.

The REPL owned all of this logic before M5. Extracted here so the non-interactive
`ragent run` command can reuse the exact same event handling (tool calls,
handoffs, streaming) without dragging in prompt_toolkit / ReplState.

Callbacks are used instead of hard-coding Rich rendering so that:

- The REPL keeps its existing panel-based UI (fancy renderer).
- `ragent run` in *plain* mode can stream tokens straight to stdout.
- `ragent run --json` can stay silent and just collect the final result.
- Tests can pass no-op callbacks and inspect the returned ``TurnResult``.

Approval flow (M6)
------------------
When an agent invokes a tool whose ``needs_approval`` says "yes", the SDK
pauses the run and surfaces a ``ToolApprovalItem`` in
``result.interruptions``. We ask the injected ``approver`` (sync callable
str, str -> bool) for a decision per pending item, log the outcome,
approve/reject on the state, and resume via ``Runner.run_streamed(agent,
state, ...)``. The loop repeats until no interruptions remain — so a
single "turn" may span multiple streaming passes and needs to accumulate
tool counts across all of them.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agents import Agent, Runner, SQLiteSession
from openai.types.responses import ResponseTextDeltaEvent

from ragent.logging import get_logger
from ragent.sessions.compaction import CompactionPolicy, CompactionResult, maybe_compact

_log = get_logger("ragent.turn")

# Cap how many approval rounds we're willing to iterate per turn. Guards
# against a pathological model that keeps re-requesting after rejections.
_MAX_APPROVAL_ROUNDS = 8

# The SDK's DEFAULT_MAX_TURNS is 10 — too tight once subagents get involved
# (a debate easily needs: 1 turn for spawns, 3 turns for ask_pro/con/judge,
# 1 turn for the wrap-up, plus retries and handoff overhead). We bump the
# default and expose an env override so pathological loops still cap out.
_DEFAULT_MAX_TURNS = 50
_ENV_MAX_TURNS = "RAGENT_MAX_TURNS"


def _resolve_max_turns() -> int:
    """Return the max_turns to pass to ``Runner.run_streamed``.

    Reads ``RAGENT_MAX_TURNS`` from the environment; falls back to
    :data:`_DEFAULT_MAX_TURNS`. Invalid / non-positive values are ignored
    with a debug log so the CLI never crashes on a stray env value.
    """
    raw = os.environ.get(_ENV_MAX_TURNS)
    if not raw:
        return _DEFAULT_MAX_TURNS
    try:
        value = int(raw)
    except ValueError:
        _log.debug("turn.max_turns.bad_env", value=raw)
        return _DEFAULT_MAX_TURNS
    if value <= 0:
        _log.debug("turn.max_turns.non_positive_env", value=value)
        return _DEFAULT_MAX_TURNS
    return value


def build_compaction_policy_from_settings(settings: Any) -> CompactionPolicy:
    """Build a `CompactionPolicy` from a Settings object.

    Kept here (rather than in settings.py) so the settings module doesn't have
    to import from `sessions`. Duck-typed on the ``ragent_compact_*`` fields.
    """
    return CompactionPolicy(
        enabled=bool(settings.ragent_compact_enabled),
        threshold=int(settings.ragent_compact_threshold),
        keep_tail=int(settings.ragent_compact_keep_tail),
    )


# Approver contract:
#   fn(tool_name, arguments_json_str) -> bool
# True approves, False rejects. Sync on purpose: interactive prompts are
# blocking anyway, and non-interactive approvers (auto-deny) are trivial.
Approver = Callable[[str, str], bool]


@dataclass
class TurnCallbacks:
    """Hooks invoked as events stream in.

    Every hook is optional; ``None`` means "ignore this event type".
    Hooks are synchronous on purpose — Rich rendering is CPU-bound and we
    don't want to force every caller to be async.
    """

    on_text_delta: Callable[[str], None] | None = None
    on_text_end: Callable[[], None] | None = None
    on_tool_call: Callable[[str, str | None], None] | None = None
    on_tool_output: Callable[[str, str], None] | None = None
    on_handoff: Callable[[str, str], None] | None = None
    on_agent_switch: Callable[[str, str], None] | None = None
    # M6: fired *before* the approver is consulted, so UIs can show a
    # panel while the y/N prompt is blocking. Second callback fires with
    # the resolved decision.
    on_approval_request: Callable[[str, str | None], None] | None = None
    on_approval_decision: Callable[[str, bool], None] | None = None


@dataclass
class TurnResult:
    """What `run_agent_turn` returns once the stream is drained."""

    final_output: str
    final_agent_name: str
    tool_calls: int
    handoffs: int
    duration_ms: int
    tokens: dict[str, int] | None = None
    tool_call_log: list[dict[str, Any]] = field(default_factory=list)
    compaction: CompactionResult | None = None
    approvals_granted: int = 0
    approvals_denied: int = 0


def _extract_tokens(result: Any) -> dict[str, int] | None:
    """Best-effort scrape of usage from the SDK's streaming result.

    The SDK exposes a `context_wrapper.usage` aggregate across all model calls
    of the turn. Field names follow the Responses API (input_tokens /
    output_tokens / total_tokens). Missing fields default to 0.
    """
    try:
        usage = result.context_wrapper.usage  # type: ignore[attr-defined]
    except AttributeError:
        return None
    if usage is None:
        return None
    out = {
        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }
    return out if any(out.values()) else None


def _sum_tokens(a: dict[str, int] | None, b: dict[str, int] | None) -> dict[str, int] | None:
    """Component-wise sum of two usage dicts (used across resumes)."""
    if a is None:
        return b
    if b is None:
        return a
    keys = set(a) | set(b)
    return {k: int(a.get(k, 0)) + int(b.get(k, 0)) for k in keys}


def _describe_approval_item(item: Any) -> tuple[str, str | None]:
    """Extract (tool_name, arguments_json_or_None) from a ToolApprovalItem.

    The SDK sometimes stores arguments on ``raw_item.arguments`` (function
    tool) and sometimes on the item directly. Duck-type our way in.
    """
    raw = getattr(item, "raw_item", None)
    tool_name = getattr(item, "tool_name", None) or getattr(raw, "name", None) or "tool"
    arguments = getattr(raw, "arguments", None)
    if arguments is None:
        return tool_name, None
    if isinstance(arguments, str):
        return tool_name, arguments
    try:
        return tool_name, json.dumps(arguments, ensure_ascii=False)
    except (TypeError, ValueError):
        return tool_name, str(arguments)


async def run_agent_turn(
    agent: Agent,
    agent_name: str,
    session: SQLiteSession,
    session_id: str,
    user_input: str,
    *,
    callbacks: TurnCallbacks | None = None,
    compactor: Agent | None = None,
    compaction_policy: CompactionPolicy | None = None,
    on_compaction: Callable[[CompactionResult], None] | None = None,
    approver: Approver | None = None,
    context: Any | None = None,
) -> TurnResult:
    """Run a single conversation turn end-to-end.

    Emits structured logs (``turn.start`` / ``tool.called`` / ``tool.output`` /
    ``handoff`` / ``turn.done``) with usage tokens when the gateway returns them.

    If ``compactor`` and ``compaction_policy`` are both provided, the session
    is opportunistically compacted before the turn starts. Compaction failures
    are swallowed (logged as ``compact.failed``) so the turn always runs.

    If the model calls a tool that ``needs_approval`` and ``approver`` is
    provided, we ask the approver per pending item and resume; if
    ``approver`` is ``None``, every request is auto-denied (safest default).

    ``context`` is passed through to ``Runner.run_streamed`` and reaches
    function tools as ``RunContextWrapper.context``. Used by the subagent
    tools to look up the parent agent and tool catalog.

    The returned ``TurnResult`` is authoritative for programmatic callers
    (``ragent run --json``, tests). Rendering — if any — happens through
    ``callbacks``; this function never touches stdout directly.
    """
    cb = callbacks or TurnCallbacks()
    turn_log = _log.bind(session_id=session_id, agent=agent_name)

    # Pre-turn: opportunistic compaction. Never raises: `maybe_compact`
    # already swallows errors and reports them via the returned reason.
    compaction: CompactionResult | None = None
    if compactor is not None and compaction_policy is not None:
        compaction = await maybe_compact(
            session=session,
            session_id=session_id,
            compactor_agent=compactor,
            policy=compaction_policy,
        )
        if compaction.ran and on_compaction is not None:
            on_compaction(compaction)

    turn_log.info("turn.start", input_chars=len(user_input))
    started = time.perf_counter()

    # Accumulators — span all approval resumes for this logical turn.
    tool_calls = 0
    handoffs = 0
    approvals_granted = 0
    approvals_denied = 0
    tool_call_log: list[dict[str, Any]] = []
    tokens_total: dict[str, int] | None = None
    current_agent_name = agent_name
    final_output = ""

    # First pass: fresh input. Later passes: resume from state.
    next_input: Any = user_input
    result: Any = None

    max_turns = _resolve_max_turns()

    for _round_idx in range(_MAX_APPROVAL_ROUNDS):
        result = Runner.run_streamed(
            agent,
            input=next_input,
            session=session,
            context=context,
            max_turns=max_turns,
        )
        text_open = False

        async for event in result.stream_events():
            if event.type == "raw_response_event":
                data = event.data
                if isinstance(data, ResponseTextDeltaEvent):
                    if cb.on_text_delta is not None:
                        cb.on_text_delta(data.delta)
                    text_open = True
                continue

            if event.type == "run_item_stream_event":
                if text_open and cb.on_text_end is not None:
                    cb.on_text_end()
                text_open = False

                name = event.name
                item = event.item
                if name == "tool_called":
                    raw = getattr(item, "raw_item", None)
                    tool_name = getattr(raw, "name", None) or "tool"
                    arguments = getattr(raw, "arguments", None)
                    if cb.on_tool_call is not None:
                        cb.on_tool_call(tool_name, arguments)
                    tool_calls += 1
                    tool_call_log.append({"name": tool_name, "arguments": arguments})
                    turn_log.info("tool.called", tool=tool_name)
                elif name == "tool_output":
                    raw = getattr(item, "raw_item", None)
                    tool_name = None
                    if isinstance(raw, dict):
                        tool_name = raw.get("name")
                    if not tool_name:
                        origin = getattr(item, "tool_origin", None)
                        tool_name = getattr(origin, "name", None) or "tool"
                    output = getattr(item, "output", None)
                    output_str = str(output) if output is not None else ""
                    if cb.on_tool_output is not None:
                        cb.on_tool_output(tool_name, output_str)
                    if tool_call_log and tool_call_log[-1].get("output") is None:
                        tool_call_log[-1]["output"] = output_str
                    turn_log.info(
                        "tool.output",
                        tool=tool_name,
                        output_chars=len(output_str),
                    )
                elif name == "handoff_occured":
                    target = getattr(item, "target_agent", None)
                    target_name = getattr(target, "name", None) or "?"
                    if cb.on_handoff is not None:
                        cb.on_handoff(current_agent_name, target_name)
                    handoffs += 1
                    turn_log.info("handoff", to=target_name)
                continue

            if event.type == "agent_updated_stream_event":
                if text_open and cb.on_text_end is not None:
                    cb.on_text_end()
                text_open = False
                new_name = event.new_agent.name
                if new_name != current_agent_name:
                    if cb.on_agent_switch is not None:
                        cb.on_agent_switch(current_agent_name, new_name)
                    turn_log = turn_log.bind(agent=new_name)
                    current_agent_name = new_name
                continue

        if text_open and cb.on_text_end is not None:
            cb.on_text_end()

        # Accumulate tokens for this pass.
        tokens_total = _sum_tokens(tokens_total, _extract_tokens(result))

        # Any pending approvals? If not, we're done.
        interruptions = list(getattr(result, "interruptions", []) or [])
        if not interruptions:
            final_output = str(getattr(result, "final_output", "") or "")
            break

        # Ask the approver per pending item.
        state = result.to_state()
        for item in interruptions:
            tool_name, args_repr = _describe_approval_item(item)
            if cb.on_approval_request is not None:
                cb.on_approval_request(tool_name, args_repr)

            if approver is None:
                decision = False
                reason = "no approver configured; auto-denied"
            else:
                try:
                    decision = bool(approver(tool_name, args_repr or ""))
                    reason = "approver decision"
                except Exception as exc:  # noqa: BLE001 — user callback
                    decision = False
                    reason = f"approver raised {type(exc).__name__}; denied"
                    turn_log.warning(
                        "shell.approver_error",
                        tool=tool_name,
                        error=str(exc),
                    )

            if cb.on_approval_decision is not None:
                cb.on_approval_decision(tool_name, decision)

            if decision:
                state.approve(item)
                approvals_granted += 1
                turn_log.info("shell.approved", tool=tool_name, reason=reason)
            else:
                state.reject(item)
                approvals_denied += 1
                turn_log.info("shell.denied", tool=tool_name, reason=reason)

        next_input = state  # resume from where we paused
    else:
        # Fell out of the loop without a `break`: we hit the round cap.
        turn_log.warning("turn.approval_rounds_exceeded", rounds=_MAX_APPROVAL_ROUNDS)
        final_output = str(getattr(result, "final_output", "") or "") if result else ""

    duration_ms = int((time.perf_counter() - started) * 1000)

    turn_log.info(
        "turn.done",
        duration_ms=duration_ms,
        tool_calls=tool_calls,
        handoffs=handoffs,
        approvals_granted=approvals_granted,
        approvals_denied=approvals_denied,
        input_tokens=(tokens_total or {}).get("input_tokens"),
        output_tokens=(tokens_total or {}).get("output_tokens"),
        total_tokens=(tokens_total or {}).get("total_tokens"),
    )

    return TurnResult(
        final_output=final_output,
        final_agent_name=current_agent_name,
        tool_calls=tool_calls,
        handoffs=handoffs,
        duration_ms=duration_ms,
        tokens=tokens_total,
        tool_call_log=tool_call_log,
        compaction=compaction,
        approvals_granted=approvals_granted,
        approvals_denied=approvals_denied,
    )
