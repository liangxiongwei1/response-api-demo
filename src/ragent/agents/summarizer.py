"""Summarizer agent: returns structured summaries as JSON.

The upstream LiteLLM gateway currently drops `text.format.type=json_schema`
from Responses API requests, so we can't rely on SDK-native structured output
(see docs/mvp1/M3 探鱼记录). We work around it by:
- describing the exact JSON shape in the instructions,
- asking the model to output ONLY that JSON (no code fences, no prose),
- validating with Pydantic after the run.

Callers should use `parse_summary(result.final_output)` to get a typed
`SummaryResult`. This module intentionally does NOT set `Agent.output_type`;
the SDK would then attempt to pass json_schema which the gateway strips,
leading to `text.format` mismatches on the response side.
"""

from __future__ import annotations

import json
import re
from typing import Any

from agents import Agent
from pydantic import BaseModel, Field, ValidationError

SUMMARIZER_INSTRUCTIONS = """\
你是 summarizer —— 结构化摘要器。你的唯一职责是把用户提供的一段文本变成结构化 JSON。

严格按下列 schema 输出,只输出 JSON 本体,不要 Markdown 代码块,不要解释文字:

{
  "title": "<字符串,一句话主题,不超过 40 字>",
  "summary": "<字符串,3-5 句摘要,准确反映原文核心内容>",
  "key_points": ["<字符串>", "..."],   // 3-6 条关键要点,每条不超过 30 字
  "sentiment": "positive" | "neutral" | "negative",
  "language": "<原文主要语言,如 zh, en, ja>"
}

要求:
- 输出必须是一个合法 JSON 对象,可直接 json.loads 解析。
- 不要包含额外字段。
- 不要输出任何 JSON 之外的字符(包括 ```json 包裹)。
- 忠于原文,不要编造事实。
"""


class SummaryResult(BaseModel):
    """Parsed output of the summarizer agent."""

    title: str = Field(..., max_length=200)
    summary: str
    key_points: list[str]
    sentiment: str
    language: str


def build_summarizer_agent(model: str) -> Agent:
    """Construct the summarizer agent (no tools, no handoffs)."""
    return Agent(
        name="summarizer",
        instructions=SUMMARIZER_INSTRUCTIONS,
        model=model,
    )


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_summary(raw: Any) -> SummaryResult:
    """Parse the summarizer agent's final output into a `SummaryResult`.

    Tolerates a few common deviations from the strict instructions:
    - Markdown code fences around the JSON (```json ... ```)
    - Leading/trailing whitespace or explanatory prose before/after the JSON
    """
    text = str(raw).strip()
    # Strip Markdown fences if present.
    stripped = _FENCE_RE.sub("", text).strip()
    # If prose surrounds the JSON, extract the outermost {...} block.
    if not stripped.startswith("{"):
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start >= 0 and end > start:
            stripped = stripped[start : end + 1]
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"summarizer did not return valid JSON: {exc}\nraw={raw!r}") from exc
    try:
        return SummaryResult.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"summarizer JSON failed schema validation: {exc}") from exc
