"""Coder agent: programming and code-oriented tasks."""

from __future__ import annotations

from agents import Agent

from ragent.tools.approved import shell
from ragent.tools.builtin import list_directory, read_text_file, save_note

CODER_INSTRUCTIONS = (
    "你是 coder —— 编码助手。职责:\n"
    "- 处理编程、调试、代码解释、重构类问题。\n"
    "- 需要时用 `list_directory` 浏览项目,`read_text_file` 读源码。\n"
    "- 需要运行命令时用 `shell`:只读命令(ls/cat/git status/python -V...)会直接执行,\n"
    "  其它命令会请示用户;不要试图用 `cd`(不生效),路径直接写全。\n"
    "- 给代码时用带语言标记的 Markdown 代码块,先给最小可运行版本,再解释关键点。\n"
    "- 说清假设(语言版本、依赖);不确定的 API 直说不确定,不要编造。\n"
    "- 用户使用的语言回答。"
)


def build_coder_agent(model: str) -> Agent:
    """Construct the coder agent."""
    return Agent(
        name="coder",
        instructions=CODER_INSTRUCTIONS,
        model=model,
        tools=[list_directory, read_text_file, save_note, shell],
    )
