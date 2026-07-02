"""Smoke test: summarizer returns structured JSON parseable via `parse_summary`.

Since the LiteLLM gateway strips `text.format.type=json_schema`, we rely on
prompt-driven structured output. This test asserts the model actually returns
schema-conformant JSON for a short input passage.
"""

from __future__ import annotations

import asyncio

from agents import Runner, SQLiteSession

from ragent.agents import build_summarizer_agent, parse_summary
from ragent.config import bootstrap

PASSAGE = (
    "近日,某互联网公司发布了新一代智能语音助手,主打低延迟与端侧推理。"
    "该助手集成了公司自研的 7B 参数小模型,在无网络环境下也能完成日程管理、天气查询、"
    "本地文件搜索等任务。测试显示,常见指令响应时间从上一代的 800ms 缩短到 300ms,"
    "同时功耗下降 40%。产品负责人表示,该助手将在下季度免费推送给所有存量用户。"
)


async def main() -> None:
    settings = bootstrap()
    agent = build_summarizer_agent(model=settings.ragent_model)

    session = SQLiteSession(session_id="smoke-summarizer")
    prompt = f"请总结下面这段文字:\n\n{PASSAGE}"
    print(f"[you]    {prompt[:60]}...\n")

    try:
        result = await Runner.run(agent, input=prompt, session=session)
        raw = result.final_output
        print("[raw model output]")
        print(raw)
        print()

        parsed = parse_summary(raw)
        print("[parsed]")
        print(f"  title       = {parsed.title}")
        print(f"  summary     = {parsed.summary}")
        print(f"  key_points  = {parsed.key_points}")
        print(f"  sentiment   = {parsed.sentiment}")
        print(f"  language    = {parsed.language}")
        assert parsed.sentiment in {"positive", "neutral", "negative"}
        assert 3 <= len(parsed.key_points) <= 6, "key_points count out of range"
        print("\n[ok] summarizer output parsed and validated")
    finally:
        session.close()


if __name__ == "__main__":
    asyncio.run(main())
