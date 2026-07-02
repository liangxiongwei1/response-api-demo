"""M2 smoke: single-turn tool call through LiteLLM gateway.

Verifies the model can be prompted to invoke a local `now` tool and stream
back both a tool_called event and a final text answer.

Note: multi-turn tool loops (2+ user turns) may still fail on the private
LiteLLM `/responses -> /chat_completions` bridge — that fix belongs in
config/compat.py, tracked as the M1 carry-over.
"""

import asyncio

from agents import Runner, SQLiteSession
from openai.types.responses import ResponseTextDeltaEvent

from ragent.agents import build_chat_agent
from ragent.config import bootstrap


async def main() -> None:
    settings = bootstrap()
    agent = build_chat_agent(model=settings.ragent_model)

    print(f"[endpoint] {settings.openai_base_url}")
    print(f"[model]    {settings.ragent_model}")
    print(f"[tools]    {[t.name for t in agent.tools]}")

    session = SQLiteSession(session_id="smoke-tools")
    try:
        prompt = "请调用 now 工具获取当前时间，并用一句话告诉我。"
        print(f"\n[you]    {prompt}")
        print("[stream]")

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
                    output = getattr(event.item, "output", None)
                    print(f"[tool_output] {output}", flush=True)
        print("\n[done]")
    finally:
        session.close()


if __name__ == "__main__":
    asyncio.run(main())
