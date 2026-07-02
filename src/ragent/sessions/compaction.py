"""Session compaction: shrink long histories to a summary + tail.

Called before each turn when `RAGENT_COMPACT_ENABLED` is on. High-level:

    if len(items) >= threshold:
        head = items[: len(items) - keep_tail]
        tail = items[-keep_tail:]
        summary_text = compactor(head)          # LLM call, may fail
        session.clear_session()
        session.add_items([system_note(summary_text), *tail])

Design notes:
- Pure functions where possible (`should_compact`, `build_history_transcript`)
  so tests don't need a real session.
- The compactor call goes through the standard `Runner.run` path so it inherits
  the same gateway / auth / compat shims as everything else.
- Any exception from the compactor is caught upstream in `turn.py` — we return
  a boolean here so callers can decide policy (log-and-continue vs abort).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from agents import Agent, Runner, SQLiteSession

from ragent.logging import get_logger

_log = get_logger("ragent.compaction")


@dataclass
class CompactionPolicy:
    """Runtime knobs for `maybe_compact`."""

    enabled: bool = True
    threshold: int = 40
    keep_tail: int = 20


@dataclass
class CompactionResult:
    """What `maybe_compact` reports back for logging / tests."""

    ran: bool
    reason: str  # "disabled" | "below_threshold" | "compacted" | "skipped_error"
    items_before: int = 0
    items_after: int = 0
    summary_chars: int = 0


SYSTEM_NOTE_PREFIX = "[history-summary]"


def should_compact(item_count: int, policy: CompactionPolicy) -> bool:
    """Return True iff compaction should run for a session of this size."""
    if not policy.enabled:
        return False
    if policy.threshold < policy.keep_tail + 2:
        # Not enough headroom to meaningfully compact — refuse.
        return False
    return item_count >= policy.threshold


def build_history_transcript(items: list[dict[str, Any]]) -> str:
    """Render a list of session items as a plain-text transcript.

    Best-effort: session items are SDK-owned dicts with varying shapes (chat
    messages, function calls, function outputs). We render every dict as a
    line prefixed by its role/type; unknown shapes fall back to a compact
    JSON dump so the compactor still has something to chew on.
    """
    lines: list[str] = []
    for it in items:
        if not isinstance(it, dict):
            lines.append(f"[unknown] {it!r}")
            continue
        role = it.get("role") or it.get("type") or "item"
        text = _extract_text(it)
        lines.append(f"[{role}] {text}")
    return "\n".join(lines)


def _extract_text(item: dict[str, Any]) -> str:
    """Same shape-tolerance as `sessions.manager._extract_text`."""
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, dict) and (t := part.get("text")):
                chunks.append(str(t))
        if chunks:
            return "\n".join(chunks)
    # Function call / output items: dump the whole dict.
    return json.dumps(item, ensure_ascii=False)


async def _run_compactor(agent: Agent, transcript: str) -> str:
    """Invoke the compactor agent on a transcript. Returns its final output.

    Does NOT use the session — the compactor operates statelessly on a single
    user turn containing the transcript to summarise.
    """
    result = await Runner.run(agent, input=transcript)
    return str(getattr(result, "final_output", "") or "").strip()


async def maybe_compact(
    session: SQLiteSession,
    session_id: str,
    compactor_agent: Agent,
    policy: CompactionPolicy,
) -> CompactionResult:
    """Compact the session in place if it exceeds the threshold.

    Returns a CompactionResult describing what happened. Never raises: on any
    error from the compactor agent (network / gateway / empty output) we log
    a warning and return ``reason="skipped_error"`` so the caller can proceed
    with the current turn regardless.
    """
    if not policy.enabled:
        return CompactionResult(ran=False, reason="disabled")

    items = await session.get_items()
    n = len(items)
    if not should_compact(n, policy):
        return CompactionResult(ran=False, reason="below_threshold", items_before=n)

    head = items[: n - policy.keep_tail]
    tail = items[n - policy.keep_tail :]
    transcript = build_history_transcript(head)

    log = _log.bind(session_id=session_id, items_before=n, head=len(head), tail=len(tail))
    log.info("compact.start")

    try:
        summary_text = await _run_compactor(compactor_agent, transcript)
    except Exception as exc:  # noqa: BLE001 — policy is log-and-continue
        log.warning("compact.failed", error=type(exc).__name__, detail=str(exc))
        return CompactionResult(
            ran=False,
            reason="skipped_error",
            items_before=n,
        )

    if not summary_text:
        log.warning("compact.empty_summary")
        return CompactionResult(
            ran=False,
            reason="skipped_error",
            items_before=n,
        )

    note_item: dict[str, Any] = {
        "role": "system",
        "content": f"{SYSTEM_NOTE_PREFIX} {summary_text}",
    }
    # Rewrite session: clear, then append [note, *tail].
    await session.clear_session()
    await session.add_items([note_item, *tail])

    items_after = 1 + len(tail)
    log.info(
        "compact.done",
        items_after=items_after,
        summary_chars=len(summary_text),
    )
    return CompactionResult(
        ran=True,
        reason="compacted",
        items_before=n,
        items_after=items_after,
        summary_chars=len(summary_text),
    )
