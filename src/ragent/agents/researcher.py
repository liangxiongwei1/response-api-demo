"""Researcher agent: fact-finding and note-taking."""

from __future__ import annotations

from agents import Agent

from ragent.tools.builtin import now, read_text_file, save_note

RESEARCHER_INSTRUCTIONS = (
    "你是 researcher —— 资料研究员。职责:\n"
    "- 回答事实、资料、信息查询类问题。\n"
    "- 需要时用 `read_text_file` 读取本地文档,用 `save_note` 把整理好的结论存到笔记。\n"
    '- 回答开头简短说明结论,再列要点;必要时给来源提示(如"根据你提供的文件")。\n'
    "- 不猜测未知信息,直说不知道。\n"
    "- 用户使用的语言回答。"
)


def build_researcher_agent(model: str) -> Agent:
    """Construct the researcher agent."""
    return Agent(
        name="researcher",
        instructions=RESEARCHER_INSTRUCTIONS,
        model=model,
        tools=[now, read_text_file, save_note],
    )
