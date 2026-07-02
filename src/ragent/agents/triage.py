"""Triage agent: routes user requests to specialist agents via handoff."""

from __future__ import annotations

from agents import Agent

from ragent.agents.coder import build_coder_agent
from ragent.agents.researcher import build_researcher_agent

TRIAGE_INSTRUCTIONS = (
    "你是 triage —— 分诊员。你的唯一职责是把用户请求转交给合适的专家 agent,不要自己回答业务问题。\n"
    "\n路由规则:\n"
    "- 编程、写代码、调试、代码解释、重构 -> 调用 `transfer_to_coder`\n"
    "- 事实、资料、信息查询、总结文档 -> 调用 `transfer_to_researcher`\n"
    '- 只是打招呼或元问题("你是谁") -> 用一句话答"我是分诊员,会把你的请求转给合适的专家",'
    "不要 handoff\n"
    "- 模糊时优先 researcher。\n"
    "\n始终第一步就选好目标并 handoff,不要先解释再 handoff。"
)


def build_triage_agent(model: str) -> Agent:
    """Construct the triage agent wired with researcher/coder handoffs."""
    researcher = build_researcher_agent(model)
    coder = build_coder_agent(model)
    return Agent(
        name="triage",
        instructions=TRIAGE_INSTRUCTIONS,
        model=model,
        handoffs=[researcher, coder],
    )
