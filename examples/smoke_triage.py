"""Smoke test: triage agent (via registry) hands off to a specialist.

Verifies the M3 wiring end-to-end:
- AgentRegistry constructs the triage agent
- Runner.run_streamed picks up the handoff and switches active agent
- final answer comes from the specialist (coder for a coding question)
"""

from __future__ import annotations

import asyncio

from agents import Runner, SQLiteSession
from openai.types.responses import ResponseTextDeltaEvent

from ragent.agents import build_default_registry
from ragent.config import bootstrap


async def main() -> None:
    settings = bootstrap()
    registry = build_default_registry(default_model=settings.ragent_model)

    triage = registry.get("triage")
    session = SQLiteSession(session_id="smoke-triage-registry")
    prompt = "帮我写一个 Python 函数,判断字符串是不是回文。"
    print(f"[you]    {prompt}\n[stream]")

    current_agent = triage.name
    try:
        result = Runner.run_streamed(triage, input=prompt, session=session)
        async for event in result.stream_events():
            if event.type == "raw_response_event":
                data = event.data
                if isinstance(data, ResponseTextDeltaEvent):
                    print(data.delta, end="", flush=True)
            elif event.type == "run_item_stream_event":
                if event.name == "tool_called":
                    raw = event.item.raw_item
                    print(
                        f"\n[tool_called] {getattr(raw, 'name', '?')}"
                        f"({getattr(raw, 'arguments', '?')})",
                        flush=True,
                    )
                elif event.name == "handoff_occured":
                    tgt = getattr(event.item, "target_agent", None)
                    tgt_name = getattr(tgt, "name", "?")
                    print(f"\n[handoff] {current_agent} -> {tgt_name}", flush=True)
                    current_agent = tgt_name
            elif event.type == "agent_updated_stream_event":
                if event.new_agent.name != current_agent:
                    print(f"\n[agent_updated] now: {event.new_agent.name}", flush=True)
                    current_agent = event.new_agent.name
        print(f"\n\n[final agent] {current_agent}")
        assert current_agent == "coder", f"expected coder to answer, got {current_agent}"
        print("[ok] triage successfully handed off to coder")
    finally:
        session.close()


if __name__ == "__main__":
    asyncio.run(main())
