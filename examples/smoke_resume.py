"""End-to-end test: memory survives across REPL restarts.

Runs `chat_loop` twice against real gateway, using the default (auto-resume)
behaviour on the second launch. Verifies the second session recalls facts
established in the first.
"""

import asyncio
import sys
from unittest.mock import patch

from ragent.agents import build_default_registry
from ragent.cli.repl import chat_loop
from ragent.config import bootstrap


class _ScriptedPrompt:
    """Fake prompt_toolkit session that yields a fixed list of user inputs."""

    def __init__(self, inputs: list[str]) -> None:
        self._inputs = list(inputs)

    async def prompt_async(self, _prompt: str) -> str:
        if not self._inputs:
            raise EOFError()
        return self._inputs.pop(0)


async def _drive(inputs: list[str], **kwargs) -> None:
    settings = bootstrap()
    registry = build_default_registry(default_model=settings.ragent_model)
    scripted = _ScriptedPrompt(inputs + ["/exit"])
    with patch("ragent.cli.repl._make_prompt_session", return_value=scripted):
        await chat_loop(settings, registry, initial_agent="chat", **kwargs)


async def main() -> None:
    print("========== LAUNCH 1: --new session, tell it a fact ==========")
    await _drive(["我叫小明，喜欢紫色。请只回复'ok'。"], start_new=True)

    print("\n========== LAUNCH 2: default (auto-resume), ask it back ==========")
    await _drive(["我叫什么名字？喜欢什么颜色？只回复答案。"])

    print("\n[done]")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(1)
