"""Tests for `ragent run` CLI wiring.

We stub `run_agent_turn` at the point it's imported into `cli.main`, so the
Typer command exercises argument parsing, session mode selection, output mode
switching (JSON / no-stream / default streaming) and exit codes — without
ever hitting an LLM.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from openai import APIConnectionError
from typer.testing import CliRunner

from ragent.cli import main as main_mod
from ragent.cli.main import app
from ragent.cli.turn import TurnResult


@pytest.fixture
def runner() -> CliRunner:
    # Typer >=0.13 dropped `mix_stderr`; stdout+stderr end up in result.output.
    return CliRunner()


@pytest.fixture
def stub_turn(monkeypatch):
    """Replace `run_agent_turn` with an async stub that records its call.

    Returns the recorder MagicMock; tests can inspect `.call_args` and set
    `.result` to whatever they want the CLI to see.
    """
    recorder = MagicMock()
    recorder.result = TurnResult(
        final_output="stub answer",
        final_agent_name="chat",
        tool_calls=0,
        handoffs=0,
        duration_ms=42,
        tokens={"input_tokens": 3, "output_tokens": 5, "total_tokens": 8},
    )

    async def _fake_turn(**kwargs):
        recorder(**kwargs)
        return recorder.result

    monkeypatch.setattr(main_mod, "run_agent_turn", _fake_turn)
    return recorder


class TestArgsAndSessionMode:
    def test_missing_task_and_no_stdin_errors(self, runner, tmp_home, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        # CliRunner supplies an empty stdin, so we hit the "task is empty"
        # branch. Either error message would be acceptable to a real user;
        # both signal "give me something to run".
        result = runner.invoke(app, ["run"], input="")
        assert result.exit_code == 1
        assert ("no task" in result.output.lower()) or ("task is empty" in result.output.lower())

    def test_default_session_is_in_memory(self, runner, tmp_home, monkeypatch, stub_turn):
        """Without --session/--resume, no row lands in sessions.db."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        result = runner.invoke(app, ["run", "hello", "--no-stream", "--no-mcp"])
        assert result.exit_code == 0, result.output
        # No persisted session file (or one with no agent_sessions row).
        db_path: Path = tmp_home / "sessions.db"
        # File may or may not exist depending on SDK; if it does, the in-memory
        # session's rows should NOT be inside it.
        if db_path.exists():
            import sqlite3

            with sqlite3.connect(db_path) as conn:
                rows = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='agent_sessions'"
                ).fetchone()
                if rows is not None:
                    n = conn.execute("SELECT COUNT(*) FROM agent_sessions").fetchone()[0]
                    assert n == 0

    def test_session_flag_persists(self, runner, tmp_home, monkeypatch, stub_turn):
        """--session <id> should open a real on-disk session."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        result = runner.invoke(
            app,
            ["run", "hello", "--session", "s-fixed", "--no-stream", "--no-mcp"],
        )
        assert result.exit_code == 0, result.output
        # The stub was called with a session whose session_id matches.
        called_kwargs = stub_turn.call_args.kwargs
        assert called_kwargs["session_id"] == "s-fixed"

    def test_resume_missing_session_fails(self, runner, tmp_home, monkeypatch, stub_turn):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        result = runner.invoke(
            app,
            ["run", "hello", "--resume", "does-not-exist", "--no-stream", "--no-mcp"],
        )
        assert result.exit_code == 1
        assert "no such session" in result.output.lower()

    def test_session_and_resume_mutually_exclusive(self, runner, tmp_home, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        result = runner.invoke(
            app,
            ["run", "hello", "--session", "a", "--resume", "b", "--no-mcp"],
        )
        assert result.exit_code == 1


class TestOutputModes:
    def test_json_mode_emits_structured_payload(
        self, runner, tmp_home, monkeypatch, stub_turn
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        result = runner.invoke(app, ["run", "hello", "--json", "--no-mcp"])
        assert result.exit_code == 0, result.output
        payload = json.loads(result.output.strip().splitlines()[-1])
        assert payload["final"] == "stub answer"
        assert payload["agent"] == "chat"
        assert payload["tool_calls"] == 0
        assert payload["duration_ms"] == 42
        assert payload["tokens"]["total_tokens"] == 8
        assert payload["persisted"] is False  # default in-memory

    def test_no_stream_prints_only_final(self, runner, tmp_home, monkeypatch, stub_turn) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        result = runner.invoke(app, ["run", "hello", "--no-stream", "--no-mcp"])
        assert result.exit_code == 0, result.output
        assert result.output.strip().endswith("stub answer")


class TestErrorMapping:
    def test_gateway_unreachable_returns_exit_2(self, runner, tmp_home, monkeypatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

        async def _boom(**kwargs):
            raise APIConnectionError(request=MagicMock())

        monkeypatch.setattr(main_mod, "run_agent_turn", _boom)

        result = runner.invoke(app, ["run", "hello", "--no-mcp"])
        assert result.exit_code == 2
        assert "gateway unreachable" in result.output.lower()


class TestAgentsListCommand:
    def test_agents_list_lists_defaults(self, runner, tmp_home, monkeypatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        result = runner.invoke(app, ["agents", "list"])
        assert result.exit_code == 0
        out = result.output
        for name in ("chat", "triage", "researcher", "coder", "summarizer"):
            assert name in out
