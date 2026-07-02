"""Tests for `ragent.stats` and the `ragent stats` CLI command.

Pure-logic tests (`load_events` / `aggregate`) drive the aggregator with
hand-crafted JSON-lines input; the CLI test writes a temp log and asserts the
command renders it and exits 0.
"""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from ragent.cli.main import app
from ragent.stats import Stats, aggregate, load_events

# --- load_events ---------------------------------------------------------


def test_load_events_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_events(tmp_path / "does-not-exist.log") == []


def test_load_events_skips_blank_and_broken_lines(tmp_path: Path) -> None:
    path = tmp_path / "ragent.log"
    path.write_text(
        "\n"
        '{"event": "turn.done", "duration_ms": 10}\n'
        "not-json-at-all\n"
        "   \n"
        '{"event": "turn.done", "duration_ms": 20}\n',
        encoding="utf-8",
    )
    events = load_events(path)
    assert len(events) == 2
    assert [e["duration_ms"] for e in events] == [10, 20]


# --- aggregate -----------------------------------------------------------


def _turn(
    *,
    duration_ms: int,
    session_id: str = "s1",
    agent: str = "chat",
    input_tokens: int | None = 10,
    output_tokens: int | None = 20,
    total_tokens: int | None = 30,
    tool_calls: int = 0,
    handoffs: int = 0,
) -> dict:
    return {
        "event": "turn.done",
        "duration_ms": duration_ms,
        "session_id": session_id,
        "agent": agent,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "tool_calls": tool_calls,
        "handoffs": handoffs,
    }


def test_aggregate_empty_returns_zero_stats() -> None:
    stats = aggregate([])
    assert stats.turns == 0
    assert stats.total_tokens == 0
    assert stats.avg_duration_ms == 0.0
    assert stats.median_duration_ms == 0
    assert stats.by_agent == {}


def test_aggregate_counts_turns_and_sums_tokens() -> None:
    events = [
        _turn(duration_ms=100, input_tokens=10, output_tokens=5, total_tokens=15),
        _turn(duration_ms=200, input_tokens=20, output_tokens=10, total_tokens=30),
        _turn(duration_ms=300, input_tokens=30, output_tokens=15, total_tokens=45),
    ]
    stats = aggregate(events)
    assert stats.turns == 3
    assert stats.total_input_tokens == 60
    assert stats.total_output_tokens == 30
    assert stats.total_tokens == 90
    assert stats.total_duration_ms == 600
    assert stats.avg_duration_ms == 200.0
    assert stats.median_duration_ms == 200


def test_aggregate_median_even_count() -> None:
    events = [_turn(duration_ms=d) for d in (10, 20, 30, 40)]
    stats = aggregate(events)
    # median of [10,20,30,40] = (20+30)/2 = 25
    assert stats.median_duration_ms == 25


def test_aggregate_tolerates_missing_token_fields() -> None:
    events = [
        _turn(duration_ms=100, input_tokens=None, output_tokens=None, total_tokens=None),
        _turn(duration_ms=100, input_tokens=5, output_tokens=5, total_tokens=10),
    ]
    stats = aggregate(events)
    assert stats.turns == 2
    assert stats.total_input_tokens == 5
    assert stats.total_output_tokens == 5
    assert stats.total_tokens == 10


def test_aggregate_by_agent_and_by_session() -> None:
    events = [
        _turn(duration_ms=1, agent="chat", session_id="a"),
        _turn(duration_ms=1, agent="chat", session_id="a"),
        _turn(duration_ms=1, agent="researcher", session_id="a"),
        _turn(duration_ms=1, agent="chat", session_id="b"),
    ]
    stats = aggregate(events)
    assert stats.by_agent["chat"] == 3
    assert stats.by_agent["researcher"] == 1
    assert stats.by_session["a"] == 3
    assert stats.by_session["b"] == 1
    assert stats.sessions_seen == {"a", "b"}


def test_aggregate_sums_tool_calls_and_handoffs_from_turn_done() -> None:
    events = [
        _turn(duration_ms=1, tool_calls=2, handoffs=1),
        _turn(duration_ms=1, tool_calls=3, handoffs=0),
    ]
    stats = aggregate(events)
    assert stats.tool_calls == 5
    assert stats.handoffs == 1


def test_aggregate_counts_compact_done_events() -> None:
    events = [
        _turn(duration_ms=1),
        {"event": "compact.done", "items_before": 42, "items_after": 21},
        {"event": "compact.done", "items_before": 40, "items_after": 20},
    ]
    stats = aggregate(events)
    assert stats.turns == 1
    assert stats.compactions == 2


def test_aggregate_ignores_unknown_events() -> None:
    events = [
        {"event": "turn.start"},
        {"event": "tool.called", "tool": "web_search"},
        {"event": "handoff", "to": "researcher"},
        _turn(duration_ms=50),
    ]
    stats = aggregate(events)
    # tool.called / handoff / turn.start don't contribute — only turn.done does.
    assert stats.turns == 1
    assert stats.tool_calls == 0
    assert stats.handoffs == 0


# --- CLI wiring ----------------------------------------------------------


def test_stats_cli_reports_empty_when_no_log(tmp_home: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    runner = CliRunner()
    result = runner.invoke(app, ["stats"])
    assert result.exit_code == 0, result.output
    assert "no `turn.done` events found" in result.output


def test_stats_cli_renders_summary(tmp_home: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    log = tmp_home / "ragent.log"
    log.write_text(
        "\n".join(
            json.dumps(e)
            for e in [
                _turn(
                    duration_ms=100,
                    agent="chat",
                    session_id="s1",
                    input_tokens=10,
                    output_tokens=20,
                    total_tokens=30,
                    tool_calls=1,
                ),
                _turn(
                    duration_ms=300,
                    agent="researcher",
                    session_id="s2",
                    input_tokens=40,
                    output_tokens=50,
                    total_tokens=90,
                    handoffs=1,
                ),
                {"event": "compact.done"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(app, ["stats"])
    assert result.exit_code == 0, result.output
    out = result.output
    # Overview facts
    assert "turns" in out and "2" in out
    assert "120" in out  # 30 + 90 total tokens
    assert "compactions" in out
    # Per-agent + per-session breakdowns rendered
    assert "chat" in out
    assert "researcher" in out
    assert "s1" in out and "s2" in out


def test_stats_dataclass_defaults() -> None:
    """Sanity: Stats() is safe to construct empty (used by CLI on fresh install)."""
    s = Stats()
    assert s.turns == 0
    assert s.durations_ms == []
    assert s.sessions_seen == set()
