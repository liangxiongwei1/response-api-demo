"""Multi-turn smoke: reproduce the LiteLLM bridge validation error."""

import asyncio

from agents import Runner, SQLiteSession
from openai.types.responses import ResponseTextDeltaEvent

from ragent.agents import build_chat_agent
from ragent.config import bootstrap


async def _one_turn(agent, session: SQLiteSession, prompt: str) -> None:
    print(f"\n[you]    {prompt}")
    print("[agent]  ", end="", flush=True)
    result = Runner.run_streamed(agent, input=prompt, session=session)
    async for event in result.stream_events():
        if event.type != "raw_response_event":
            continue
        data = event.data
        if isinstance(data, ResponseTextDeltaEvent):
            print(data.delta, end="", flush=True)
    print()


async def main() -> None:
    settings = bootstrap()
    # No tools -> isolates the multi-turn history bridge problem from the
    # Qwen tool-unwrapping problem.
    agent = build_chat_agent(model=settings.ragent_model, with_tools=False)

    session = SQLiteSession(session_id="smoke-multiturn")
    try:
        await _one_turn(agent, session, "我叫小明，喜欢蓝色。请记住。")
        await _one_turn(agent, session, "我叫什么？喜欢什么颜色？")
    finally:
        session.close()

    print("\n[done]")


if __name__ == "__main__":
    asyncio.run(main())
