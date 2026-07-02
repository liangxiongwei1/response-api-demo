"""Non-interactive smoke test: verify SDK -> LiteLLM roundtrip works."""

import asyncio

from agents import Runner
from openai.types.responses import ResponseTextDeltaEvent

from ragent.agents import build_chat_agent
from ragent.config import bootstrap


async def main() -> None:
    settings = bootstrap()
    agent = build_chat_agent(model=settings.ragent_model)

    print(f"[endpoint] {settings.openai_base_url}")
    print(f"[model]    {settings.ragent_model}")
    print(f"[headers]  {list(settings.parse_extra_headers().keys())}")
    print("[prompt]   你好，一句话自我介绍")
    print("[reply]    ", end="", flush=True)

    result = Runner.run_streamed(agent, input="你好，一句话自我介绍")
    async for event in result.stream_events():
        if event.type != "raw_response_event":
            continue
        data = event.data
        if isinstance(data, ResponseTextDeltaEvent):
            print(data.delta, end="", flush=True)

    print("\n[done]")


if __name__ == "__main__":
    asyncio.run(main())
