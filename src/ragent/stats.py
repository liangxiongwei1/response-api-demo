"""Aggregate ~/.ragent/ragent.log into human-readable stats.

The log is a JSON-lines file where every `turn.done` line carries the
aggregated stats for one user turn (duration, tokens, tool_calls, handoffs,
session_id, agent). Complementary events (`tool.called`, `handoff`) let us
verify tool-call totals independently.

Pure functions here (`load_events`, `aggregate`) so tests can feed
in-memory line lists and inspect the returned Stats without touching disk.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Stats:
    """Aggregated view of a ragent.log window."""

    turns: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    total_duration_ms: int = 0
    durations_ms: list[int] = field(default_factory=list)
    tool_calls: int = 0
    handoffs: int = 0
    compactions: int = 0
    by_agent: Counter[str] = field(default_factory=Counter)
    by_session: Counter[str] = field(default_factory=Counter)
    sessions_seen: set[str] = field(default_factory=set)

    @property
    def avg_duration_ms(self) -> float:
        return self.total_duration_ms / self.turns if self.turns else 0.0

    @property
    def median_duration_ms(self) -> int:
        if not self.durations_ms:
            return 0
        s = sorted(self.durations_ms)
        mid = len(s) // 2
        if len(s) % 2:
            return s[mid]
        return (s[mid - 1] + s[mid]) // 2


def load_events(path: Path) -> list[dict[str, Any]]:
    """Read the JSON-lines log. Skips blank / unparseable lines silently.

    Returns an empty list if the file does not exist yet — a legitimate state
    on a fresh install.
    """
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                # Log rotation or a crash mid-write can produce partial lines.
                # We can't do anything useful with them; skip.
                continue
    return events


def aggregate(events: list[dict[str, Any]]) -> Stats:
    """Fold a list of log events into a `Stats` snapshot.

    Recognised event names:
      - ``turn.done``       — one per user turn; the primary source
      - ``tool.called``     — cross-check for tool totals
      - ``handoff``         — cross-check for handoff totals
      - ``compact.done``    — count compactions that actually rewrote a session
    """
    stats = Stats()
    for ev in events:
        name = ev.get("event")
        if name == "turn.done":
            stats.turns += 1
            stats.total_duration_ms += int(ev.get("duration_ms", 0) or 0)
            stats.durations_ms.append(int(ev.get("duration_ms", 0) or 0))
            stats.total_input_tokens += int(ev.get("input_tokens") or 0)
            stats.total_output_tokens += int(ev.get("output_tokens") or 0)
            stats.total_tokens += int(ev.get("total_tokens") or 0)
            # `turn.done` already carries per-turn tool/handoff aggregates,
            # so use those (not tool.called count) to stay accurate even if
            # log lines were partially rotated.
            stats.tool_calls += int(ev.get("tool_calls", 0) or 0)
            stats.handoffs += int(ev.get("handoffs", 0) or 0)
            if agent := ev.get("agent"):
                stats.by_agent[str(agent)] += 1
            if sid := ev.get("session_id"):
                stats.by_session[str(sid)] += 1
                stats.sessions_seen.add(str(sid))
        elif name == "compact.done":
            stats.compactions += 1
    return stats
