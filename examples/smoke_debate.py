"""Smoke test: dynamic subagents debate (M10) against the real gateway.

Goal: verify the chat agent, given a debate topic, will:
1. Call ``spawn_subagent`` at least twice to create pro / con (and
   ideally a judge) personae.
2. Actually dispatch to them via ``agent(name=..., prompt=...)`` to
   hear each side argue, in the SAME session.
3. Produce a final synthesis using the subagents' outputs.

Post-refactor there is a SINGLE dispatch tool called ``agent``; the
``name`` argument selects which subagent handles the prompt (mirrors
Claude Code / Codex). We assert not only "dispatched at least twice"
but also "dispatched to distinct names" so a mode-collapse regression
(model calling agent(name='judge', ...) for every side) fails loudly.

This is a manual regression against the LiteLLM gateway — mocked tests
in ``tests/test_subagents.py`` cover the spawn/list/dispatch invariants,
but only a live model exercises whether the LLM actually picks the
right ``name`` argument.

Run with .env pointed at a working gateway::

    .venv/bin/python examples/smoke_debate.py
"""

from __future__ import annotations

import asyncio
import json

from agents import Runner, SQLiteSession
from openai.types.responses import ResponseTextDeltaEvent

from ragent.agents import build_default_registry, build_session_context
from ragent.agents.subagents import SubagentCallbacks
from ragent.config import bootstrap

# ANSI colours make it obvious who's speaking in the transcript.
_RESET = "\033[0m"
_COLORS = ["\033[35m", "\033[34m", "\033[36m", "\033[33m", "\033[32m", "\033[31m"]


def _color(name: str) -> str:
    return _COLORS[hash(name) % len(_COLORS)]


class _Transcript:
    """Track counts + open text state so the smoke can assert invariants.

    We deliberately keep this stateful (across parent + subagents) rather
    than sprinkling globals — makes the assertions at the end obvious.
    """

    def __init__(self) -> None:
        self.spawn_calls = 0
        self.spawned_names: list[str] = []
        # Names passed as the ``name`` arg of each ``agent(...)`` call.
        self.dispatch_calls: list[str] = []
        self.parent_text_open = False
        self.sub_text_open: dict[str, bool] = {}

    # --- parent ---
    def parent_delta(self, delta: str) -> None:
        if not self.parent_text_open:
            print("\n[chat] ", end="", flush=True)
            self.parent_text_open = True
        print(delta, end="", flush=True)

    def parent_text_end(self) -> None:
        if self.parent_text_open:
            print(flush=True)
            self.parent_text_open = False

    def parent_tool_called(self, tool: str, args: str | None) -> None:
        self.parent_text_end()
        print(f"\n[chat:tool→] {tool}({(args or '')[:200]})", flush=True)
        if tool == "spawn_subagent":
            self.spawn_calls += 1
            # Pull the `name` field out of the JSON args if we can.
            try:
                data = json.loads(args or "{}")
                nm = data.get("name")
                if isinstance(nm, str):
                    self.spawned_names.append(nm)
            except json.JSONDecodeError:
                pass
        elif tool == "agent":
            try:
                data = json.loads(args or "{}")
                nm = data.get("name")
                if isinstance(nm, str):
                    self.dispatch_calls.append(nm)
            except json.JSONDecodeError:
                pass

    def parent_tool_output(self, tool: str, out: str) -> None:
        # For dispatches we've already streamed the subagent live; skip
        # echoing the aggregated result. Show non-dispatch tool results
        # verbosely so `spawn_subagent`'s status is visible.
        if tool == "agent":
            return
        snippet = out if len(out) <= 200 else out[:200] + "…"
        print(f"[chat:tool←] {tool}: {snippet}", flush=True)

    # --- subagents ---
    def sub_start(self, name: str) -> None:
        self.parent_text_end()
        self.sub_text_open[name] = False

    def sub_delta(self, name: str, delta: str) -> None:
        self.parent_text_end()
        if not self.sub_text_open.get(name):
            c = _color(name)
            print(f"\n  {c}┃ [{name}]{_RESET} ", end="", flush=True)
            self.sub_text_open[name] = True
        print(delta, end="", flush=True)

    def sub_text_end(self, name: str) -> None:
        if self.sub_text_open.get(name):
            print(flush=True)
            self.sub_text_open[name] = False

    def sub_tool_called(self, name: str, tool: str, args: str | None) -> None:
        self.sub_text_end(name)
        c = _color(name)
        print(f"  {c}[{name}:tool→]{_RESET} {tool}({(args or '')[:120]})", flush=True)

    def sub_tool_output(self, name: str, tool: str, out: str) -> None:
        self.sub_text_end(name)
        c = _color(name)
        snippet = out if len(out) <= 160 else out[:160] + "…"
        print(f"  {c}[{name}:tool←]{_RESET} {tool}: {snippet}", flush=True)


PROMPT = (
    "我们来办一场辩论会,题目:「躺平是当代年轻人合理的选择」。\n\n"
    "请你担任主持人,通过 subagent 工具完成整场辩论:\n"
    "1. 先用 `spawn_subagent` 创建三位分身: `pro`(正方辩手,主张躺平合理)、\n"
    "   `con`(反方辩手,反对躺平)、`judge`(中立裁判,负责总结)。\n"
    "2. 用 `agent` 工具依次让正方立论、反方立论、裁判总结。每次调用时,\n"
    "   `name` 参数必须准确匹配当轮该发言的角色 —— 不要把正方的问题发给\n"
    "   judge,也不要把反方的问题发给 pro。\n"
    "3. 请注意 subagent 之间互相看不到对方的发言。你需要在给 judge 的\n"
    "   prompt 里,把正方和反方刚刚说过的原话(或核心论点)完整传过去,\n"
    "   否则 judge 无内容可评。\n"
    "4. 全部三次 dispatch 完成后,直接用 1-2 句话向用户汇报辩论结果,\n"
    "   不要再重复调用工具。"
)


async def main() -> None:
    settings = bootstrap()
    registry = build_default_registry(default_model=settings.ragent_model)
    chat = registry.get("chat")

    transcript = _Transcript()
    callbacks = SubagentCallbacks(
        on_start=transcript.sub_start,
        on_text_delta=transcript.sub_delta,
        on_text_end=transcript.sub_text_end,
        on_tool_called=transcript.sub_tool_called,
        on_tool_output=transcript.sub_tool_output,
    )
    session_ctx = build_session_context(
        chat,
        model=settings.ragent_model,
        callbacks=callbacks,
        registry=registry,
    )

    session = SQLiteSession(session_id="smoke-debate")
    print(f"[you] {PROMPT}\n")

    try:
        result = Runner.run_streamed(chat, input=PROMPT, session=session, context=session_ctx)
        async for event in result.stream_events():
            if event.type == "raw_response_event":
                data = event.data
                if isinstance(data, ResponseTextDeltaEvent):
                    transcript.parent_delta(data.delta)
                continue
            if event.type == "run_item_stream_event":
                if event.name == "tool_called":
                    raw = event.item.raw_item
                    transcript.parent_tool_called(
                        getattr(raw, "name", "?"),
                        getattr(raw, "arguments", None),
                    )
                elif event.name == "tool_output":
                    raw = getattr(event.item, "raw_item", None)
                    tool_name = raw.get("name") if isinstance(raw, dict) else None
                    if not tool_name:
                        origin = getattr(event.item, "tool_origin", None)
                        tool_name = getattr(origin, "name", None) or "?"
                    output = getattr(event.item, "output", None)
                    transcript.parent_tool_output(tool_name, str(output or ""))
                continue
        transcript.parent_text_end()

        print("\n" + "=" * 60)
        print(f"[final] {(result.final_output or '')[:400]}")
        print("=" * 60)
        print(f"spawn_subagent calls  : {transcript.spawn_calls}")
        print(f"spawned names         : {transcript.spawned_names}")
        print(f"agent() dispatch calls: {transcript.dispatch_calls}")
        print(f"live subagents in ctx : {list(session_ctx.subagents.keys())}")

        assert transcript.spawn_calls >= 2, (
            f"model should have spawned at least 2 subagents, got {transcript.spawn_calls}"
        )
        assert len(transcript.dispatch_calls) >= 2, (
            "model should have dispatched via agent() at least twice, "
            f"got {transcript.dispatch_calls}"
        )
        # The critical regression check: the model must dispatch to DISTINCT
        # subagents. If it collapses to always calling agent(name='judge'),
        # this fires and we know the routing is broken.
        distinct = set(transcript.dispatch_calls)
        assert len(distinct) >= 2, (
            f"model should dispatch to at least 2 distinct subagents; "
            f"only saw {distinct}. Names available were "
            f"{list(session_ctx.subagents.keys())}."
        )
        assert len(session_ctx.subagents) >= 2, (
            f"SessionContext should track spawned subagents, got {session_ctx.subagents}"
        )
        print("\nOK — dynamic subagent debate smoke completed.")
    finally:
        session.close()


if __name__ == "__main__":
    asyncio.run(main())
