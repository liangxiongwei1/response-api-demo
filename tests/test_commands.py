"""Tests for `ragent.cli.commands.dispatch` and slash-command handlers.

We build a `ReplState` around fake session objects to avoid opening SQLite.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

from ragent.agents import build_default_registry
from ragent.cli.commands import ReplState, dispatch
from ragent.sessions import SessionManager


class _FakeSession:
    """Stand-in for `agents.SQLiteSession`: only supports what commands touch."""

    def __init__(self, sid: str) -> None:
        self.session_id = sid
        self.closed = False
        self.cleared = False

    async def clear_session(self) -> None:
        self.cleared = True

    def close(self) -> None:
        self.closed = True


def _make_state(tmp_path: Path) -> ReplState:
    registry = build_default_registry("model-x")
    manager = SessionManager(db_path=tmp_path / "sessions.db")
    state = ReplState(
        agent=registry.get("chat"),
        agent_name="chat",
        registry=registry,
        session=_FakeSession("s-1"),  # type: ignore[arg-type]
        session_id="s-1",
        manager=manager,
    )
    # Mirror REPL bootstrap so session-scoped subagent context is available.
    state.rebuild_session_ctx(model="model-x")
    return state


def _run(coro):
    return asyncio.run(coro)


class TestDispatchRouting:
    def test_non_slash_line_is_not_handled(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        result = _run(dispatch(state, "hello world"))
        assert result.handled is False
        assert result.consume_turn is False

    def test_unknown_command_still_handled(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        result = _run(dispatch(state, "/nope"))
        assert result.handled is True

    def test_exit_sets_flag(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        _run(dispatch(state, "/exit"))
        assert state.should_exit is True

    def test_quit_alias_sets_flag(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        _run(dispatch(state, "/quit"))
        assert state.should_exit is True

    def test_clear_calls_session_clear(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        _run(dispatch(state, "/clear"))
        assert state.session.cleared is True


class TestAgentCommand:
    def test_agent_use_switches_agent(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        _run(dispatch(state, "/agent use coder"))
        assert state.agent_name == "coder"
        assert state.agent.name == "coder"

    def test_agent_use_same_name_is_noop(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        original = state.agent
        _run(dispatch(state, "/agent use chat"))
        assert state.agent is original
        assert state.agent_name == "chat"

    def test_agent_use_unknown_leaves_state(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        _run(dispatch(state, "/agent use nope"))
        assert state.agent_name == "chat"

    def test_agent_use_without_target(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        _run(dispatch(state, "/agent use"))
        # No target -> no change, just an error panel.
        assert state.agent_name == "chat"


class TestSessionCommand:
    def test_session_new_swaps_ids(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        # Force manager.new_session_id + manager.open to be predictable.
        state.manager = MagicMock(spec=SessionManager)
        state.manager.new_session_id.return_value = "s-new"
        new_sess = _FakeSession("s-new")
        state.manager.open.return_value = new_sess

        _run(dispatch(state, "/session new"))
        assert state.session_id == "s-new"
        assert state.session is new_sess

    def test_session_load_missing_arg(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        state.manager = MagicMock(spec=SessionManager)
        _run(dispatch(state, "/session load"))
        # Manager should NOT be touched when args are missing.
        state.manager.open.assert_not_called()

    def test_session_delete_current_refuses(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        state.manager = MagicMock(spec=SessionManager)
        _run(dispatch(state, "/session delete s-1"))
        state.manager.delete.assert_not_called()

    def test_session_delete_other_calls_manager(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        state.manager = MagicMock(spec=SessionManager)
        state.manager.delete.return_value = True
        _run(dispatch(state, "/session delete s-other"))
        state.manager.delete.assert_called_once_with("s-other")


class TestSubagentLifecycle:
    """Session boundary must wipe spawned subagents (M10).

    Post-refactor: spawn no longer mutates parent.tools; instead we
    check the ``session_ctx.subagents`` dict directly. Builtin subagents
    (auto-registered from the registry) survive resets; spawned ones don't.
    """

    def _spawn_fake_subagent(self, state: ReplState, name: str, source: str = "spawned") -> None:
        """Register a subagent record on the current session_ctx."""
        from ragent.agents.subagents import SubagentRecord

        assert state.session_ctx is not None
        state.session_ctx.register(
            SubagentRecord(
                name=name,
                role="test",
                tool_names=[],
                agent=state.agent,
                source=source,  # type: ignore[arg-type]
            )
        )

    def test_session_new_resets_subagents(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        assert state.session_ctx is not None
        self._spawn_fake_subagent(state, "pro")
        assert "pro" in state.session_ctx.subagents

        state.manager = MagicMock(spec=SessionManager)
        state.manager.new_session_id.return_value = "s-new"
        state.manager.open.return_value = _FakeSession("s-new")

        _run(dispatch(state, "/session new"))
        # Fresh session_ctx: spawned subagents gone.
        assert state.session_ctx is not None
        assert "pro" not in state.session_ctx.subagents

    def test_clear_resets_subagents(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        assert state.session_ctx is not None
        self._spawn_fake_subagent(state, "con")
        assert "con" in state.session_ctx.subagents

        _run(dispatch(state, "/clear"))

        # /clear calls session_ctx.reset() in-place — spawned dropped.
        assert "con" not in state.session_ctx.subagents

    def test_agent_use_resets_subagents_on_previous_agent(self, tmp_path: Path) -> None:
        state = _make_state(tmp_path)
        prev_ctx = state.session_ctx
        assert prev_ctx is not None
        self._spawn_fake_subagent(state, "pro")
        assert "pro" in prev_ctx.subagents

        _run(dispatch(state, "/agent use coder"))

        # Old ctx got reset before being replaced.
        assert "pro" not in prev_ctx.subagents
        # And the new active agent has its own SessionContext.
        assert state.session_ctx is not None
        assert state.session_ctx.parent_agent is state.agent
        assert state.agent_name == "coder"

    def test_builtin_subagents_survive_reset(self, tmp_path: Path) -> None:
        """Reset drops spawned subagents but preserves builtin ones."""
        state = _make_state(tmp_path)
        assert state.session_ctx is not None
        self._spawn_fake_subagent(state, "researcher", source="builtin")
        self._spawn_fake_subagent(state, "adhoc", source="spawned")

        _run(dispatch(state, "/clear"))

        assert "researcher" in state.session_ctx.subagents
        assert "adhoc" not in state.session_ctx.subagents
