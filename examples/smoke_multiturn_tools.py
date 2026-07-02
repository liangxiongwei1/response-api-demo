"""Multi-turn AND tool-using smoke: full stress test of the compat shim."""

import asyncio

from agents import Runner, SQLiteSession
from openai.types.responses import ResponseTextDeltaEvent

from ragent.agents import build_chat_agent
from ragent.config import bootstrap


async def _one_turn(agent, session, prompt: str) -> None:
    print(f"\n[you]    {prompt}")
    print("[stream] ", end="", flush=True)
    result = Runner.run_streamed(agent, input=prompt, session=session)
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
            elif event.name == "tool_output":
                print(f"[tool_output] {getattr(event.item, 'output', '')}", flush=True)
    print()


async def main() -> None:
    settings = bootstrap()
    agent = build_chat_agent(model=settings.ragent_model)
    session = SQLiteSession(session_id="smoke-multiturn-tools")
    try:
        await _one_turn(agent, session, "现在几点了？调用 now 工具告诉我。")
        await _one_turn(agent, session, "刚才你调用了什么工具？")
        await _one_turn(
            agent,
            session,
            "把上一步的时间保存成一条笔记，标题'当前时间快照'。",
        )
    finally:
        session.close()
    print("\n[done]")


if __name__ == "__main__":
    asyncio.run(main())
