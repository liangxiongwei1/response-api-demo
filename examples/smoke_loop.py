"""Smoke test: verify SDK's internal tool-use loop can chain multiple tools
within a single user turn.

Task: "先获取当前时间,然后把它保存为笔记" — requires calling `now` first,
then `save_note` with the result. If SDK's loop works, both tools fire in
one Runner.run_streamed invocation.
"""

import asyncio

from agents import Runner, SQLiteSession
from openai.types.responses import ResponseTextDeltaEvent

from ragent.agents import build_chat_agent
from ragent.config import bootstrap


async def main() -> None:
    settings = bootstrap()
    agent = build_chat_agent(model=settings.ragent_model)
    session = SQLiteSession(session_id="smoke-loop")

    prompt = (
        "请先调用 now 工具获取当前时间,"
        "然后调用 save_note 工具把这个时间保存为标题为'timestamp'的笔记。"
        "全部完成后再回复我。"
    )
    print(f"[you]    {prompt}\n[stream]")

    tool_call_count = 0
    try:
        result = Runner.run_streamed(agent, input=prompt, session=session)
        async for event in result.stream_events():
            if event.type == "raw_response_event":
                data = event.data
                if isinstance(data, ResponseTextDeltaEvent):
                    print(data.delta, end="", flush=True)
            elif event.type == "run_item_stream_event":
                if event.name == "tool_called":
                    tool_call_count += 1
                    raw = event.item.raw_item
                    print(
                        f"\n[tool_called #{tool_call_count}] "
                        f"{getattr(raw, 'name', '?')}({getattr(raw, 'arguments', '?')})",
                        flush=True,
                    )
                elif event.name == "tool_output":
                    print(f"[tool_output] {getattr(event.item, 'output', '')}", flush=True)
    finally:
        session.close()

    print(f"\n\n[loop iterations] {tool_call_count} tool call(s) in one turn")


if __name__ == "__main__":
    asyncio.run(main())
