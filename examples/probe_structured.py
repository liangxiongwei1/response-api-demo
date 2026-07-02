"""Probe: does SDK output_type=Pydantic work through the current gateway?

Ask agent for a structured summary and verify SDK parses into a Pydantic model.
"""

import asyncio

from agents import Agent, Runner
from pydantic import BaseModel, Field

from ragent.config import bootstrap


class Summary(BaseModel):
    title: str = Field(description="A one-line title.")
    bullets: list[str] = Field(description="Three key points.")
    sentiment: str = Field(description="One of: positive, neutral, negative.")


async def main() -> None:
    settings = bootstrap()
    agent = Agent(
        name="summarizer",
        instructions="你是内容摘要器。总是以指定 JSON 结构返回。",
        model=settings.ragent_model,
        output_type=Summary,
    )

    prompt = (
        "总结这段话:『昨天团队完成了 M2 阶段的工具与会话功能,虽然网关有兼容性问题,"
        "但通过 shim 解决了。今天开始 M3,推进多 Agent 与 MCP。』"
    )
    print(f"[you]    {prompt}")

    result = await Runner.run(agent, input=prompt)
    final = result.final_output
    print(f"\n[type]   {type(final).__name__}")
    print(f"[title]  {final.title}")
    print("[bullets]")
    for b in final.bullets:
        print(f"  - {b}")
    print(f"[sentiment] {final.sentiment}")


if __name__ == "__main__":
    asyncio.run(main())
