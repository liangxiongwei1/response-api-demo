"""Tests for dynamic subagents (M10, post-``agent(name, prompt)`` refactor).

We exercise ``spawn_subagent`` / ``list_subagents`` / ``agent`` through
their underlying async ``on_invoke_tool`` entry point (that's what the
SDK's Runner does at execution time). This lets us test policy — name
validation, unknown-tool rejection, per-session cap, ``reset()``
semantics, dispatch routing — without a real LLM in the loop.

The dispatch tool (``agent``) is tested by stubbing ``Runner.run_streamed``
so we control what events the subagent's stream emits and can assert the
SubagentCallbacks fire in the right order.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from agents import Agent, function_tool
from agents.tool_context import ToolContext
from openai.types.responses import ResponseTextDeltaEvent

from ragent.agents.subagents import (
    _MAX_SUBAGENTS,
    SessionContext,
    SubagentCallbacks,
    SubagentRecord,
    _dispatch_to_subagent,
    agent,
    build_session_context,
    list_subagents,
    spawn_subagent,
)

# --- Fixtures -----------------------------------------------------------


@function_tool
def _dummy_now() -> str:
    """A stand-in for a real tool the parent already owns."""
    return "2026-07-02"


@function_tool
def _dummy_note(topic: str) -> str:
    return f"noted: {topic}"


@pytest.fixture
def parent_agent() -> Agent:
    """Chat-like parent with two normal tools + all three subagent tools.

    Mirrors how ``build_chat_agent`` composes SUBAGENT_TOOLS with DEFAULT_TOOLS.
    """
    return Agent(
        name="chat",
        instructions="you are chat",
        model="test-model",
        tools=[_dummy_now, _dummy_note, spawn_subagent, list_subagents, agent],
    )


@pytest.fixture
def session_ctx(parent_agent: Agent) -> SessionContext:
    return build_session_context(parent_agent, model="test-model")


def _wrap(ctx: SessionContext, tool_name: str = "spawn_subagent") -> ToolContext[SessionContext]:
    # ToolContext is what the SDK actually hands function tools; a bare
    # RunContextWrapper triggers AttributeError deep in the error handler.
    return ToolContext(
        context=ctx,
        tool_name=tool_name,
        tool_call_id="test-call",
        tool_arguments="{}",
    )


async def _invoke(tool, ctx: SessionContext, **kwargs) -> str:
    """Run a @function_tool through its SDK entry point, JSON-encoded args."""
    return await tool.on_invoke_tool(_wrap(ctx, tool_name=tool.name), json.dumps(kwargs))


# --- build_session_context ---------------------------------------------


class TestBuildSessionContext:
    def test_catalog_excludes_subagent_tools(self, parent_agent: Agent) -> None:
        ctx = build_session_context(parent_agent, model="m")
        # spawn_subagent / list_subagents / agent are NOT candidate tools for
        # a subagent to reuse — subagents shouldn't spawn subagents.
        assert "spawn_subagent" not in ctx.available_tools
        assert "list_subagents" not in ctx.available_tools
        assert "agent" not in ctx.available_tools
        # But regular tools are captured.
        assert "_dummy_now" in ctx.available_tools
        assert "_dummy_note" in ctx.available_tools

    def test_no_registry_no_builtins(self, parent_agent: Agent) -> None:
        ctx = build_session_context(parent_agent, model="m")
        assert ctx.subagents == {}

    def test_registry_populates_builtins(self, parent_agent: Agent) -> None:
        """Only agents in the curated allowlist get preregistered."""
        # Build a fake registry with 4 entries — 2 in the allowlist, 2 out.
        researcher = Agent(name="researcher", instructions="r", model="m", tools=[_dummy_now])
        coder = Agent(name="coder", instructions="c", model="m", tools=[])
        triage = Agent(name="triage", instructions="t", model="m", tools=[])
        chat = Agent(name="chat", instructions="chat", model="m", tools=[])
        registry = MagicMock()
        registry.entries.return_value = [
            MagicMock(name="chat", description="chat desc"),
            MagicMock(name="triage", description="triage desc"),
            MagicMock(name="researcher", description="research"),
            MagicMock(name="coder", description="code"),
        ]
        # MagicMock() auto-generates .name unless we set it explicitly.
        for e, n in zip(
            registry.entries.return_value,
            ["chat", "triage", "researcher", "coder"],
            strict=True,
        ):
            e.name = n
        registry.get.side_effect = lambda name: {
            "chat": chat,
            "triage": triage,
            "researcher": researcher,
            "coder": coder,
        }[name]

        ctx = build_session_context(parent_agent, model="m", registry=registry)
        assert set(ctx.subagents.keys()) == {"researcher", "coder"}
        assert ctx.subagents["researcher"].source == "builtin"
        # researcher had one tool → tool_names captured.
        assert "_dummy_now" in ctx.subagents["researcher"].tool_names


# --- spawn_subagent ----------------------------------------------------


class TestSpawnSubagent:
    async def test_spawn_registers_without_touching_parent_tools(
        self, session_ctx: SessionContext, parent_agent: Agent
    ) -> None:
        """Post-refactor: spawn no longer mutates parent.tools."""
        before = list(parent_agent.tools)
        result = await _invoke(
            spawn_subagent,
            session_ctx,
            name="pro",
            role="正方辩手",
            instructions="you argue pro",
            tool_names=None,
        )
        assert "spawned subagent 'pro'" in result
        assert parent_agent.tools == before  # untouched
        assert "pro" in session_ctx.subagents
        assert session_ctx.subagents["pro"].source == "spawned"
        # The status message points the LLM at the ``agent`` tool.
        assert "agent(name='pro'" in result

    async def test_spawn_with_tool_subset(self, session_ctx: SessionContext) -> None:
        result = await _invoke(
            spawn_subagent,
            session_ctx,
            name="notekeeper",
            role="note keeper",
            instructions="save notes",
            tool_names=["_dummy_note"],
        )
        assert "spawned" in result
        rec = session_ctx.subagents["notekeeper"]
        assert rec.tool_names == ["_dummy_note"]
        # The subagent Agent has exactly those tools.
        assert [getattr(t, "name", None) for t in rec.agent.tools] == ["_dummy_note"]

    @pytest.mark.parametrize(
        "bad_name",
        ["", "  ", "has space", "hy-phen", "unicode-中", "x" * 33],
    )
    async def test_rejects_invalid_names(self, session_ctx: SessionContext, bad_name: str) -> None:
        result = await _invoke(
            spawn_subagent,
            session_ctx,
            name=bad_name,
            role="x",
            instructions="x",
            tool_names=None,
        )
        assert result.startswith("[error]")
        assert bad_name not in session_ctx.subagents

    async def test_rejects_duplicate_name(self, session_ctx: SessionContext) -> None:
        await _invoke(
            spawn_subagent,
            session_ctx,
            name="dup",
            role="a",
            instructions="a",
            tool_names=None,
        )
        result = await _invoke(
            spawn_subagent,
            session_ctx,
            name="dup",
            role="b",
            instructions="b",
            tool_names=None,
        )
        assert "already exists" in result

    async def test_rejects_unknown_tool(self, session_ctx: SessionContext) -> None:
        result = await _invoke(
            spawn_subagent,
            session_ctx,
            name="x",
            role="x",
            instructions="x",
            tool_names=["no_such_tool"],
        )
        assert "unknown tool" in result
        assert "x" not in session_ctx.subagents

    async def test_enforces_max_subagents(self, session_ctx: SessionContext) -> None:
        for i in range(_MAX_SUBAGENTS):
            await _invoke(
                spawn_subagent,
                session_ctx,
                name=f"sub{i}",
                role="r",
                instructions="i",
                tool_names=None,
            )
        # One more should hit the cap.
        overflow = await _invoke(
            spawn_subagent,
            session_ctx,
            name="over_the_limit",
            role="r",
            instructions="i",
            tool_names=None,
        )
        assert "limit reached" in overflow
        assert "over_the_limit" not in session_ctx.subagents


# --- list_subagents ----------------------------------------------------


class TestListSubagents:
    async def test_empty_by_default(self, session_ctx: SessionContext) -> None:
        out = await _invoke(list_subagents, session_ctx)
        assert "no subagents registered" in out

    async def test_lists_spawned_with_source_tag(self, session_ctx: SessionContext) -> None:
        await _invoke(
            spawn_subagent,
            session_ctx,
            name="pro",
            role="正方",
            instructions="p",
            tool_names=["_dummy_now"],
        )
        out = await _invoke(list_subagents, session_ctx)
        assert "pro" in out
        assert "[spawned]" in out
        assert "_dummy_now" in out

    async def test_lists_builtin_with_source_tag(self, session_ctx: SessionContext) -> None:
        # Manually inject a builtin-style record (skipping the registry path).
        session_ctx.register(
            SubagentRecord(
                name="researcher",
                role="fact finder",
                tool_names=["_dummy_now"],
                agent=Agent(name="researcher", instructions="r", model="m", tools=[_dummy_now]),
                source="builtin",
            )
        )
        out = await _invoke(list_subagents, session_ctx)
        assert "researcher" in out
        assert "[builtin]" in out


# --- reset -------------------------------------------------------------


class TestReset:
    async def test_reset_drops_spawned_keeps_builtin(self, session_ctx: SessionContext) -> None:
        session_ctx.register(
            SubagentRecord(
                name="researcher",
                role="fact finder",
                tool_names=[],
                agent=Agent(name="researcher", instructions="r", model="m", tools=[]),
                source="builtin",
            )
        )
        await _invoke(
            spawn_subagent,
            session_ctx,
            name="pro",
            role="p",
            instructions="p",
            tool_names=None,
        )
        assert set(session_ctx.subagents) == {"researcher", "pro"}

        session_ctx.reset()

        assert set(session_ctx.subagents) == {"researcher"}
        # Spawned records are gone; builtin is intact.
        assert session_ctx.subagents["researcher"].source == "builtin"

    async def test_reset_is_idempotent(self, session_ctx: SessionContext) -> None:
        session_ctx.reset()
        session_ctx.reset()  # No error.

    async def test_reset_allows_respawn_with_same_name(self, session_ctx: SessionContext) -> None:
        await _invoke(
            spawn_subagent,
            session_ctx,
            name="reused",
            role="a",
            instructions="a",
            tool_names=None,
        )
        session_ctx.reset()
        result = await _invoke(
            spawn_subagent,
            session_ctx,
            name="reused",
            role="b",
            instructions="b",
            tool_names=None,
        )
        assert "spawned subagent 'reused'" in result


# --- agent (dispatch) --------------------------------------------------


class _FakeEvent:
    def __init__(self, type_: str, **kw) -> None:
        self.type = type_
        for k, v in kw.items():
            setattr(self, k, v)


class _FakeStream:
    """Stand-in for ``Runner.run_streamed()`` return value."""

    def __init__(self, events: list, final_output: str = "") -> None:
        self._events = events
        self.final_output = final_output

    async def stream_events(self):
        for e in self._events:
            yield e


def _text_delta(text: str) -> _FakeEvent:
    data = MagicMock(spec=ResponseTextDeltaEvent)
    data.delta = text
    return _FakeEvent("raw_response_event", data=data)


def _tool_called(name: str, args: str) -> _FakeEvent:
    raw = MagicMock()
    raw.name = name
    raw.arguments = args
    item = MagicMock()
    item.raw_item = raw
    return _FakeEvent("run_item_stream_event", name="tool_called", item=item)


def _tool_output(name: str, output: str) -> _FakeEvent:
    origin = MagicMock()
    origin.name = name
    item = MagicMock()
    item.raw_item = None
    item.tool_origin = origin
    item.output = output
    return _FakeEvent("run_item_stream_event", name="tool_output", item=item)


class TestAgentDispatch:
    async def test_dispatch_to_missing_subagent(self, session_ctx: SessionContext) -> None:
        out = await _invoke(agent, session_ctx, name="nobody", prompt="hi")
        assert "no subagent named 'nobody'" in out

    async def test_dispatch_streams_text_and_returns_final(
        self, session_ctx: SessionContext, monkeypatch
    ) -> None:
        # Manually register a subagent so we don't have to go through spawn.
        sub = Agent(name="pro", instructions="pro", model="m", tools=[])
        session_ctx.register(
            SubagentRecord(name="pro", role="正方", tool_names=[], agent=sub, source="spawned")
        )

        stream = _FakeStream(
            events=[_text_delta("hel"), _text_delta("lo")],
            final_output="hello",
        )
        monkeypatch.setattr(
            "ragent.agents.subagents.Runner.run_streamed",
            lambda subagent, input: stream,
        )

        deltas: list[str] = []
        text_ends: list[str] = []
        starts: list[str] = []
        session_ctx.callbacks.on_start = lambda name: starts.append(name)
        session_ctx.callbacks.on_text_delta = lambda name, d: deltas.append(d)
        session_ctx.callbacks.on_text_end = lambda name: text_ends.append(name)

        result = await _invoke(agent, session_ctx, name="pro", prompt="say hi")

        assert result == "hello"
        assert starts == ["pro"]
        assert deltas == ["hel", "lo"]
        # Text was open at stream end → on_text_end fired once.
        assert text_ends == ["pro"]

    async def test_dispatch_forwards_tool_events(
        self, session_ctx: SessionContext, monkeypatch
    ) -> None:
        sub = Agent(name="researcher", instructions="r", model="m", tools=[])
        session_ctx.register(
            SubagentRecord(name="researcher", role="r", tool_names=[], agent=sub, source="builtin")
        )
        stream = _FakeStream(
            events=[
                _text_delta("thinking"),
                _tool_called("_dummy_now", "{}"),
                _tool_output("_dummy_now", "2026-07-02"),
            ],
            final_output="done",
        )
        monkeypatch.setattr(
            "ragent.agents.subagents.Runner.run_streamed",
            lambda subagent, input: stream,
        )

        tool_calls: list[tuple[str, str, str | None]] = []
        tool_outs: list[tuple[str, str, str]] = []
        text_ends: list[str] = []
        session_ctx.callbacks.on_tool_called = lambda n, t, a: tool_calls.append((n, t, a))
        session_ctx.callbacks.on_tool_output = lambda n, t, o: tool_outs.append((n, t, o))
        session_ctx.callbacks.on_text_end = lambda name: text_ends.append(name)

        await _invoke(agent, session_ctx, name="researcher", prompt="what time")

        # Transition from text-delta → tool_called must fire on_text_end first.
        assert text_ends == ["researcher"]
        assert tool_calls == [("researcher", "_dummy_now", "{}")]
        assert tool_outs == [("researcher", "_dummy_now", "2026-07-02")]

    async def test_dispatch_with_blank_callbacks_no_crash(
        self, session_ctx: SessionContext, monkeypatch
    ) -> None:
        """Blank callbacks path (used by --json / --no-stream)."""
        sub = Agent(name="silent", instructions="s", model="m", tools=[])
        session_ctx.register(
            SubagentRecord(name="silent", role="s", tool_names=[], agent=sub, source="spawned")
        )
        stream = _FakeStream(events=[_text_delta("hi"), _tool_called("t", "{}")], final_output="ok")
        monkeypatch.setattr(
            "ragent.agents.subagents.Runner.run_streamed",
            lambda subagent, input: stream,
        )
        out = await _invoke(agent, session_ctx, name="silent", prompt="p")
        assert out == "ok"

    async def test_dispatch_helper_uses_record_directly(self, monkeypatch) -> None:
        """_dispatch_to_subagent is directly testable — no @function_tool layer."""
        sub = Agent(name="direct", instructions="d", model="m", tools=[])
        record = SubagentRecord(name="direct", role="r", tool_names=[], agent=sub, source="spawned")
        stream = _FakeStream(events=[_text_delta("yo")], final_output="yo")
        monkeypatch.setattr(
            "ragent.agents.subagents.Runner.run_streamed",
            lambda subagent, input: stream,
        )
        deltas: list[str] = []
        cbs = SubagentCallbacks(on_text_delta=lambda name, d: deltas.append(d))
        result = await _dispatch_to_subagent(record, "hi", cbs)
        assert result == "yo"
        assert deltas == ["yo"]
