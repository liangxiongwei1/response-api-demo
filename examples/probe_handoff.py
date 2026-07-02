"""Probe: does SDK Handoff work through the current gateway?

triage agent has two possible handoffs (researcher, coder). Ask a coding
question and see if triage transfers to coder.
"""

import asyncio

from agents import Agent, Runner, SQLiteSession
from openai.types.responses import ResponseTextDeltaEvent

from ragent.config import bootstrap


async def main() -> None:
    settings = bootstrap()
    model = settings.ragent_model

    researcher = Agent(
        name="researcher",
        instructions="你是资料研究员。回答问题时,一句话说明你是 researcher。",
        model=model,
    )
    coder = Agent(
        name="coder",
        instructions="你是编码助手。回答问题时,一句话说明你是 coder。",
        model=model,
    )
    triage = Agent(
        name="triage",
        instructions=(
            "你是分诊员。收到用户问题后判断应该交给谁:\n"
            "- 编程/代码/调试问题 -> 调用 transfer_to_coder\n"
            "- 事实/资料/信息查询 -> 调用 transfer_to_researcher\n"
            "无法确定时选 researcher。不要自己回答业务问题。"
        ),
        model=model,
        handoffs=[researcher, coder],
    )

    session = SQLiteSession(session_id="probe-handoff")
    prompt = "帮我写一个 Python 函数计算斐波那契数列。"
    print(f"[you]    {prompt}\n[stream]")

    try:
        result = Runner.run_streamed(triage, input=prompt, session=session)
        current_agent = "triage"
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
                    print(f"\n[handoff] to '{event.item.target_agent.name}'", flush=True)
                    current_agent = event.item.target_agent.name
                elif event.name == "tool_output":
                    print(f"[tool_output] {getattr(event.item, 'output', '')}", flush=True)
            elif event.type == "agent_updated_stream_event":
                print(f"\n[agent_updated] now: {event.new_agent.name}", flush=True)
                current_agent = event.new_agent.name

        print(f"\n\n[final agent] {current_agent}")
    finally:
        session.close()


if __name__ == "__main__":
    asyncio.run(main())
