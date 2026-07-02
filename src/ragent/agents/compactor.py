"""Compactor agent: shrinks long conversations to a single system-note.

Called when a session grows past the compaction threshold. Reads a
transcript of the oldest history items and returns a compact, plain-text
summary that will be prepended to the session as a synthetic system message.

Intentionally kept tool-less and MCP-less: it consumes plain text and emits
plain text, so an accidental tool call would be a bug, not a feature.
"""

from __future__ import annotations

from agents import Agent

COMPACTOR_INSTRUCTIONS = """\
你是 compactor —— 对话历史压缩器。你的唯一职责是把一段较长的用户/助手对话历史
浓缩为一段简洁的“上下文快照”,供后续对话继续引用。

用户消息给你的是历史对话原文(role/content 序列)。你必须输出:

- 纯文本,不使用 Markdown 代码块。
- 3-8 段短句(或短段),覆盖:
  1) 用户身份、偏好、目标(如果历史里出现过);
  2) 已经达成的结论、给出过的关键信息、答应过用户的事;
  3) 未完成的任务、悬而未决的问题;
  4) 已经调用过的工具及其重要输出(简写)。
- 忠于原文,不要编造事实,不要主观评价。
- 不要以“摘要:”“总结:”这种字面开头,直接进入内容即可。
- 中文原文用中文输出,英文原文用英文。
"""


def build_compactor_agent(model: str) -> Agent:
    """Construct the compactor agent (no tools, no handoffs)."""
    return Agent(
        name="compactor",
        instructions=COMPACTOR_INSTRUCTIONS,
        model=model,
    )
