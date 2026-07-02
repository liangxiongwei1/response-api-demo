"""Tests for `ragent.sessions.compaction`.

We use real in-memory `SQLiteSession` for the session side and stub
`Runner.run` for the compactor side, so nothing hits the gateway.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from agents import SQLiteSession

from ragent.sessions.compaction import (
    SYSTEM_NOTE_PREFIX,
    CompactionPolicy,
    build_history_transcript,
    maybe_compact,
    should_compact,
)


class TestShouldCompact:
    def test_disabled_never_compacts(self) -> None:
        assert should_compact(9999, CompactionPolicy(enabled=False)) is False

    def test_below_threshold_skips(self) -> None:
        assert should_compact(39, CompactionPolicy(threshold=40, keep_tail=20)) is False

    def test_at_threshold_triggers(self) -> None:
        assert should_compact(40, CompactionPolicy(threshold=40, keep_tail=20)) is True

    def test_pathological_config_refuses(self) -> None:
        """Threshold too close to keep_tail leaves nothing to summarise."""
        # threshold=10 keep_tail=9 -> only 1 item to summarise; not worth it.
        assert should_compact(10, CompactionPolicy(threshold=10, keep_tail=9)) is False


class TestBuildTranscript:
    def test_renders_user_and_assistant_lines(self) -> None:
        out = build_history_transcript(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ]
        )
        assert "[user] hi" in out
        assert "[assistant] hello" in out

    def test_flattens_array_content(self) -> None:
        out = build_history_transcript(
            [
                {
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "part 1"}],
                }
            ]
        )
        assert "part 1" in out

    def test_dumps_tool_calls_as_json(self) -> None:
        out = build_history_transcript(
            [{"type": "function_call", "name": "now", "arguments": '{"tz":8}'}]
        )
        # Tool-call items dump their whole dict.
        assert "function_call" in out and "now" in out


@pytest.fixture
async def session_with_items():
    """Return a helper that builds an in-memory session with N items."""

    async def _make(n: int) -> SQLiteSession:
        s = SQLiteSession(session_id="t", db_path=":memory:")
        items: list[dict[str, Any]] = []
        for i in range(n):
            role = "user" if i % 2 == 0 else "assistant"
            items.append({"role": role, "content": f"msg-{i}"})
        await s.add_items(items)
        return s

    return _make


class TestMaybeCompact:
    async def test_disabled_returns_disabled(self, session_with_items) -> None:
        s = await session_with_items(100)
        res = await maybe_compact(
            session=s,
            session_id="t",
            compactor_agent=MagicMock(),
            policy=CompactionPolicy(enabled=False),
        )
        assert res.ran is False
        assert res.reason == "disabled"
        # Session untouched.
        assert len(await s.get_items()) == 100

    async def test_below_threshold_returns_below_threshold(self, session_with_items) -> None:
        s = await session_with_items(10)
        res = await maybe_compact(
            session=s,
            session_id="t",
            compactor_agent=MagicMock(),
            policy=CompactionPolicy(threshold=40, keep_tail=20),
        )
        assert res.ran is False
        assert res.reason == "below_threshold"
        assert res.items_before == 10
        assert len(await s.get_items()) == 10

    async def test_at_threshold_compacts_session(self, session_with_items, monkeypatch) -> None:
        s = await session_with_items(40)
        # Stub the compactor's Runner.run to return a fixed summary.
        stub_result = MagicMock()
        stub_result.final_output = "user asked X; assistant answered Y"

        async def _fake_run(agent, input):
            assert "msg-0" in input  # oldest item should be in the transcript
            return stub_result

        monkeypatch.setattr("ragent.sessions.compaction.Runner.run", _fake_run)

        res = await maybe_compact(
            session=s,
            session_id="t",
            compactor_agent=MagicMock(name="compactor"),
            policy=CompactionPolicy(threshold=40, keep_tail=20),
        )
        assert res.ran is True
        assert res.reason == "compacted"
        assert res.items_before == 40
        # After: 1 summary note + 20 tail items.
        assert res.items_after == 21

        items = await s.get_items()
        assert len(items) == 21
        # First item is the summary system-note.
        assert items[0]["role"] == "system"
        assert items[0]["content"].startswith(SYSTEM_NOTE_PREFIX)
        assert "asked X" in items[0]["content"]
        # Tail preserved verbatim: last item is msg-39.
        assert items[-1]["content"] == "msg-39"
        # Tail preserved verbatim: first tail item is msg-20.
        assert items[1]["content"] == "msg-20"

    async def test_compactor_error_skips_without_touching_session(
        self, session_with_items, monkeypatch
    ) -> None:
        s = await session_with_items(50)

        async def _boom(agent, input):
            raise RuntimeError("gateway down")

        monkeypatch.setattr("ragent.sessions.compaction.Runner.run", _boom)

        res = await maybe_compact(
            session=s,
            session_id="t",
            compactor_agent=MagicMock(),
            policy=CompactionPolicy(threshold=40, keep_tail=20),
        )
        assert res.ran is False
        assert res.reason == "skipped_error"
        assert res.items_before == 50
        # Session must not have been mutated on failure.
        items = await s.get_items()
        assert len(items) == 50

    async def test_empty_summary_skips(self, session_with_items, monkeypatch) -> None:
        s = await session_with_items(50)
        stub = MagicMock()
        stub.final_output = "   "  # whitespace-only counts as empty

        async def _fake_run(agent, input):
            return stub

        monkeypatch.setattr("ragent.sessions.compaction.Runner.run", _fake_run)

        res = await maybe_compact(
            session=s,
            session_id="t",
            compactor_agent=MagicMock(),
            policy=CompactionPolicy(threshold=40, keep_tail=20),
        )
        assert res.ran is False
        assert res.reason == "skipped_error"
        assert len(await s.get_items()) == 50
