"""Tests for `ragent.cli.turn.run_agent_turn`.

We stub `Runner.run_streamed` so no gateway call is made. The point of these
tests is: (1) callbacks fire on the right event types, (2) TurnResult is
assembled correctly (tool_calls / handoffs / tokens / final_output),
(3) an agent switch flips ``final_agent_name``.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from openai.types.responses import ResponseTextDeltaEvent

from ragent.cli.turn import (
    _DEFAULT_MAX_TURNS,
    TurnCallbacks,
    _resolve_max_turns,
    run_agent_turn,
)


class _FakeEvent:
    def __init__(self, type_: str, **kw: Any) -> None:
        self.type = type_
        for k, v in kw.items():
            setattr(self, k, v)


class _FakeStream:
    """Stand-in for `Runner.run_streamed()` return value.

    Only the pieces `run_agent_turn` reads are populated: `stream_events()`
    async iterator, `final_output`, `context_wrapper.usage`.
    """

    def __init__(
        self,
        events: list[Any],
        final_output: str = "",
        usage: Any = None,
    ) -> None:
        self._events = events
        self.final_output = final_output
        self.context_wrapper = MagicMock()
        self.context_wrapper.usage = usage

    async def stream_events(self):
        for e in self._events:
            yield e


def _delta(text: str) -> _FakeEvent:
    return _FakeEvent(
        "raw_response_event",
        data=ResponseTextDeltaEvent(
            type="response.output_text.delta",
            delta=text,
            content_index=0,
            item_id="msg_1",
            output_index=0,
            sequence_number=0,
            logprobs=[],
        ),
    )


def _tool_called(name: str, arguments: str) -> _FakeEvent:
    raw = MagicMock()
    raw.name = name
    raw.arguments = arguments
    return _FakeEvent(
        "run_item_stream_event",
        name="tool_called",
        item=MagicMock(raw_item=raw),
    )


def _tool_output(name: str, output: str) -> _FakeEvent:
    item = MagicMock()
    item.raw_item = {"name": name}
    item.output = output
    return _FakeEvent("run_item_stream_event", name="tool_output", item=item)


def _agent_switch(new_name: str) -> _FakeEvent:
    new_agent = MagicMock()
    new_agent.name = new_name
    return _FakeEvent("agent_updated_stream_event", new_agent=new_agent)


@pytest.fixture
def patch_runner(monkeypatch):
    """Yield a helper that installs a canned stream on Runner.run_streamed."""

    def _install(events: list[Any], final_output: str = "", usage: Any = None) -> None:
        stream = _FakeStream(events, final_output=final_output, usage=usage)
        monkeypatch.setattr(
            "ragent.cli.turn.Runner.run_streamed",
            lambda agent, input, session, context=None, max_turns=None: stream,
        )

    return _install


class TestRunAgentTurnBasics:
    async def test_text_deltas_stream_and_final_output_returned(self, patch_runner) -> None:
        patch_runner([_delta("hi "), _delta("there")], final_output="hi there")

        buf: list[str] = []
        cb = TurnCallbacks(on_text_delta=buf.append, on_text_end=lambda: buf.append("<end>"))
        result = await run_agent_turn(
            agent=MagicMock(),
            agent_name="chat",
            session=MagicMock(),
            session_id="s-1",
            user_input="ping",
            callbacks=cb,
        )
        assert "".join(buf).replace("<end>", "") == "hi there"
        assert result.final_output == "hi there"
        assert result.final_agent_name == "chat"
        assert result.tool_calls == 0
        assert result.handoffs == 0

    async def test_no_callbacks_still_works(self, patch_runner) -> None:
        """Absence of callbacks must not raise (the JSON / --no-stream paths)."""
        patch_runner([_delta("x")], final_output="x")
        result = await run_agent_turn(
            agent=MagicMock(),
            agent_name="chat",
            session=MagicMock(),
            session_id="s-1",
            user_input="ping",
        )
        assert result.final_output == "x"


class TestToolTracking:
    async def test_tool_call_and_output_recorded(self, patch_runner) -> None:
        patch_runner(
            [
                _tool_called("now", '{"tz":8}'),
                _tool_output("now", "2026-01-01T00:00:00+08:00"),
                _delta("done"),
            ],
            final_output="done",
        )

        calls: list[tuple[str, str | None]] = []
        outs: list[tuple[str, str]] = []
        cb = TurnCallbacks(
            on_tool_call=lambda n, a: calls.append((n, a)),
            on_tool_output=lambda n, o: outs.append((n, o)),
        )

        result = await run_agent_turn(
            agent=MagicMock(),
            agent_name="chat",
            session=MagicMock(),
            session_id="s-1",
            user_input="what time",
            callbacks=cb,
        )

        assert result.tool_calls == 1
        assert calls == [("now", '{"tz":8}')]
        assert outs == [("now", "2026-01-01T00:00:00+08:00")]
        # tool_call_log stitches together call args + output for --json.
        assert result.tool_call_log == [
            {"name": "now", "arguments": '{"tz":8}', "output": "2026-01-01T00:00:00+08:00"}
        ]


class TestAgentSwitch:
    async def test_agent_switch_updates_final_agent_name(self, patch_runner) -> None:
        patch_runner(
            [_agent_switch("coder"), _delta("code!")],
            final_output="code!",
        )

        switches: list[tuple[str, str]] = []
        cb = TurnCallbacks(on_agent_switch=lambda s, d: switches.append((s, d)))

        result = await run_agent_turn(
            agent=MagicMock(),
            agent_name="triage",
            session=MagicMock(),
            session_id="s-1",
            user_input="please code",
            callbacks=cb,
        )

        assert switches == [("triage", "coder")]
        assert result.final_agent_name == "coder"
        # handoff_occured wasn't emitted, so handoff counter stays 0 (matches
        # observed behaviour of the private gateway).
        assert result.handoffs == 0

    async def test_agent_switch_to_same_name_is_noop(self, patch_runner) -> None:
        patch_runner([_agent_switch("chat"), _delta("hi")], final_output="hi")

        switches: list[tuple[str, str]] = []
        cb = TurnCallbacks(on_agent_switch=lambda s, d: switches.append((s, d)))

        result = await run_agent_turn(
            agent=MagicMock(),
            agent_name="chat",
            session=MagicMock(),
            session_id="s-1",
            user_input="hi",
            callbacks=cb,
        )
        assert switches == []
        assert result.final_agent_name == "chat"


class TestUsageExtraction:
    async def test_usage_scraped_when_present(self, patch_runner) -> None:
        usage = MagicMock()
        usage.input_tokens = 12
        usage.output_tokens = 34
        usage.total_tokens = 46
        patch_runner([_delta("x")], final_output="x", usage=usage)

        result = await run_agent_turn(
            agent=MagicMock(),
            agent_name="chat",
            session=MagicMock(),
            session_id="s-1",
            user_input="ping",
        )
        assert result.tokens == {
            "input_tokens": 12,
            "output_tokens": 34,
            "total_tokens": 46,
        }

    async def test_usage_all_zero_returns_none(self, patch_runner) -> None:
        """We treat an all-zero usage block as 'gateway didn't report'."""
        usage = MagicMock()
        usage.input_tokens = 0
        usage.output_tokens = 0
        usage.total_tokens = 0
        patch_runner([_delta("x")], final_output="x", usage=usage)

        result = await run_agent_turn(
            agent=MagicMock(),
            agent_name="chat",
            session=MagicMock(),
            session_id="s-1",
            user_input="ping",
        )
        assert result.tokens is None

    async def test_usage_missing_returns_none(self, patch_runner) -> None:
        patch_runner([_delta("x")], final_output="x", usage=None)

        result = await run_agent_turn(
            agent=MagicMock(),
            agent_name="chat",
            session=MagicMock(),
            session_id="s-1",
            user_input="ping",
        )
        assert result.tokens is None


class TestApprovalFlow:
    """Approval loop: SDK signals interruptions, we resume with state."""

    @staticmethod
    def _install_two_pass_stream(
        monkeypatch,
        *,
        pass1: _FakeStream,
        pass2: _FakeStream,
    ) -> list[Any]:
        """Wire two consecutive Runner.run_streamed calls.

        First call returns `pass1` (pending approvals). Second call — with
        the state object as `input` — returns `pass2`. Returns the list of
        inputs seen, so tests can assert the resume payload.
        """
        seen_inputs: list[Any] = []
        streams = iter([pass1, pass2])

        def _fake(agent, input, session, context=None, max_turns=None):  # noqa: A002 — mirrors SDK arg name
            seen_inputs.append(input)
            return next(streams)

        monkeypatch.setattr("ragent.cli.turn.Runner.run_streamed", _fake)
        return seen_inputs

    def _make_pending_stream(self, tool_name: str, arguments: str) -> _FakeStream:
        raw = MagicMock()
        raw.name = tool_name
        raw.arguments = arguments
        approval_item = MagicMock()
        approval_item.tool_name = tool_name
        approval_item.raw_item = raw

        state = MagicMock()
        stream = _FakeStream(events=[], final_output="")
        stream.interruptions = [approval_item]
        stream.to_state = MagicMock(return_value=state)
        # Attach state so callers can assert approve/reject.
        stream._state_stub = state  # type: ignore[attr-defined]
        return stream

    async def test_approved_call_resumes_and_records_grant(self, monkeypatch) -> None:
        pending = self._make_pending_stream("shell", '{"command": "rm -rf /"}')
        after = _FakeStream(
            events=[_delta("done")],
            final_output="done",
        )
        after.interruptions = []
        seen_inputs = self._install_two_pass_stream(monkeypatch, pass1=pending, pass2=after)

        approvals: list[tuple[str, str]] = []

        def approver(name: str, args: str) -> bool:
            approvals.append((name, args))
            return True

        result = await run_agent_turn(
            agent=MagicMock(),
            agent_name="chat",
            session=MagicMock(),
            session_id="s-1",
            user_input="please rm",
            approver=approver,
        )

        # Approver saw the shell request with its json args.
        assert approvals == [("shell", '{"command": "rm -rf /"}')]
        # State was mutated: approve() called, reject() not.
        pending._state_stub.approve.assert_called_once()  # type: ignore[attr-defined]
        pending._state_stub.reject.assert_not_called()  # type: ignore[attr-defined]
        # Resume: second Runner call took the state (not the original prompt).
        assert seen_inputs[0] == "please rm"
        assert seen_inputs[1] is pending._state_stub  # type: ignore[attr-defined]
        # Counters on TurnResult.
        assert result.approvals_granted == 1
        assert result.approvals_denied == 0
        assert result.final_output == "done"

    async def test_denied_call_still_resumes_and_records_deny(self, monkeypatch) -> None:
        pending = self._make_pending_stream("shell", '{"command": "curl badhost"}')
        after = _FakeStream(
            events=[_delta("aborted, doing something else")],
            final_output="aborted, doing something else",
        )
        after.interruptions = []
        self._install_two_pass_stream(monkeypatch, pass1=pending, pass2=after)

        result = await run_agent_turn(
            agent=MagicMock(),
            agent_name="chat",
            session=MagicMock(),
            session_id="s-1",
            user_input="please curl",
            approver=lambda n, a: False,
        )

        pending._state_stub.reject.assert_called_once()  # type: ignore[attr-defined]
        pending._state_stub.approve.assert_not_called()  # type: ignore[attr-defined]
        assert result.approvals_granted == 0
        assert result.approvals_denied == 1

    async def test_no_approver_auto_denies(self, monkeypatch) -> None:
        """Without an approver, pending calls are auto-rejected (safe default)."""
        pending = self._make_pending_stream("shell", '{"command": "rm x"}')
        after = _FakeStream(events=[_delta("ok")], final_output="ok")
        after.interruptions = []
        self._install_two_pass_stream(monkeypatch, pass1=pending, pass2=after)

        result = await run_agent_turn(
            agent=MagicMock(),
            agent_name="chat",
            session=MagicMock(),
            session_id="s-1",
            user_input="try",
        )

        pending._state_stub.reject.assert_called_once()  # type: ignore[attr-defined]
        assert result.approvals_denied == 1

    async def test_approver_exception_denies_and_logs(self, monkeypatch) -> None:
        pending = self._make_pending_stream("shell", '{"command": "x"}')
        after = _FakeStream(events=[_delta("k")], final_output="k")
        after.interruptions = []
        self._install_two_pass_stream(monkeypatch, pass1=pending, pass2=after)

        def broken(name: str, args: str) -> bool:
            raise RuntimeError("approver crashed")

        result = await run_agent_turn(
            agent=MagicMock(),
            agent_name="chat",
            session=MagicMock(),
            session_id="s-1",
            user_input="x",
            approver=broken,
        )
        assert result.approvals_denied == 1
        assert result.approvals_granted == 0

    async def test_approval_callbacks_fire(self, monkeypatch) -> None:
        pending = self._make_pending_stream("shell", '{"command": "ls"}')
        after = _FakeStream(events=[_delta("ok")], final_output="ok")
        after.interruptions = []
        self._install_two_pass_stream(monkeypatch, pass1=pending, pass2=after)

        requested: list[tuple[str, str | None]] = []
        decided: list[tuple[str, bool]] = []
        cb = TurnCallbacks(
            on_approval_request=lambda n, a: requested.append((n, a)),
            on_approval_decision=lambda n, ok: decided.append((n, ok)),
        )
        await run_agent_turn(
            agent=MagicMock(),
            agent_name="chat",
            session=MagicMock(),
            session_id="s-1",
            user_input="ls?",
            callbacks=cb,
            approver=lambda n, a: True,
        )
        assert requested == [("shell", '{"command": "ls"}')]
        assert decided == [("shell", True)]


class TestResolveMaxTurns:
    def test_default_when_env_missing(self, monkeypatch) -> None:
        monkeypatch.delenv("RAGENT_MAX_TURNS", raising=False)
        assert _resolve_max_turns() == _DEFAULT_MAX_TURNS

    def test_env_override(self, monkeypatch) -> None:
        monkeypatch.setenv("RAGENT_MAX_TURNS", "200")
        assert _resolve_max_turns() == 200

    def test_bad_env_falls_back(self, monkeypatch) -> None:
        monkeypatch.setenv("RAGENT_MAX_TURNS", "not-a-number")
        assert _resolve_max_turns() == _DEFAULT_MAX_TURNS

    def test_non_positive_env_falls_back(self, monkeypatch) -> None:
        monkeypatch.setenv("RAGENT_MAX_TURNS", "0")
        assert _resolve_max_turns() == _DEFAULT_MAX_TURNS
        monkeypatch.setenv("RAGENT_MAX_TURNS", "-5")
        assert _resolve_max_turns() == _DEFAULT_MAX_TURNS

    async def test_max_turns_passed_to_runner(self, monkeypatch, patch_runner) -> None:
        """Regression: value from env must reach Runner.run_streamed."""
        monkeypatch.setenv("RAGENT_MAX_TURNS", "77")
        captured: dict[str, Any] = {}

        stream = _FakeStream([_delta("ok")], final_output="ok")

        def _fake_run_streamed(agent, input, session, context=None, max_turns=None):
            captured["max_turns"] = max_turns
            return stream

        monkeypatch.setattr("ragent.cli.turn.Runner.run_streamed", _fake_run_streamed)
        await run_agent_turn(
            agent=MagicMock(),
            agent_name="chat",
            session=MagicMock(),
            session_id="s-1",
            user_input="hi",
        )
        assert captured["max_turns"] == 77
