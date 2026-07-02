"""Agent registry: single source of truth for named agents in the REPL.

Design goals:
- Central place to look up an agent by short name (`chat`, `triage`, ...).
- Lazy construction: agents are built on first access, so we don't pay the
  cost (or trigger side effects) for agents the user never asks for.
- Model can be overridden per lookup (rarely needed, but handy for tests).
- Optional MCP servers can be attached to every agent (see `attach_mcp_servers`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from agents import Agent
from agents.mcp import MCPServer

from ragent.agents.chat import build_chat_agent
from ragent.agents.coder import build_coder_agent
from ragent.agents.compactor import build_compactor_agent
from ragent.agents.researcher import build_researcher_agent
from ragent.agents.summarizer import build_summarizer_agent
from ragent.agents.triage import build_triage_agent

AgentFactory = Callable[[str], Agent]


@dataclass
class AgentEntry:
    name: str
    description: str
    factory: AgentFactory


@dataclass
class AgentRegistry:
    """Name-indexed registry of agent factories with a small instance cache."""

    default_model: str
    _entries: dict[str, AgentEntry] = field(default_factory=dict)
    _cache: dict[str, Agent] = field(default_factory=dict)
    _mcp_servers: list[MCPServer] = field(default_factory=list)

    def register(self, name: str, description: str, factory: AgentFactory) -> None:
        self._entries[name] = AgentEntry(name=name, description=description, factory=factory)

    def names(self) -> list[str]:
        return list(self._entries.keys())

    def entries(self) -> list[AgentEntry]:
        return list(self._entries.values())

    def has(self, name: str) -> bool:
        return name in self._entries

    def attach_mcp_servers(self, servers: Sequence[MCPServer]) -> None:
        """Attach MCP servers to every agent built by this registry.

        Must be called before the first `get(name)` for a given agent, or the
        cached instance will lack the servers. In practice we call it once,
        right after building the registry.
        """
        self._mcp_servers = list(servers)
        # Invalidate cache since attached servers changed.
        self._cache.clear()

    def get(self, name: str, model: str | None = None) -> Agent:
        """Return a built agent, constructing on first use.

        If `model` is provided and differs from the cache key, a fresh instance
        is built (and NOT cached) — treat that as a one-off.
        """
        if name not in self._entries:
            raise KeyError(f"unknown agent: {name}")
        if model is not None and model != self.default_model:
            return self._decorate(self._entries[name].factory(model))
        cached = self._cache.get(name)
        if cached is None:
            cached = self._decorate(self._entries[name].factory(self.default_model))
            self._cache[name] = cached
        return cached

    def _decorate(self, agent: Agent) -> Agent:
        """Apply registry-wide extras (MCP servers) to a freshly-built agent.

        Special-cases: the ``compactor`` agent is a pure text summariser and
        must not accidentally invoke MCP tools mid-summary. Same rationale
        would apply to any future utility agent — extend the skip list here.
        """
        if not self._mcp_servers:
            return agent
        if agent.name in {"compactor"}:
            return agent
        return agent.clone(mcp_servers=list(self._mcp_servers))


def build_default_registry(default_model: str, *, with_tools: bool = True) -> AgentRegistry:
    """Return the standard set of built-in agents used by the REPL."""
    reg = AgentRegistry(default_model=default_model)
    reg.register(
        "chat",
        "General-purpose assistant with local tools (default).",
        lambda m: build_chat_agent(model=m, with_tools=with_tools),
    )
    reg.register(
        "triage",
        "Router that hands off to a specialist (researcher / coder).",
        build_triage_agent,
    )
    reg.register(
        "researcher",
        "Fact-finding and note-taking specialist.",
        build_researcher_agent,
    )
    reg.register(
        "coder",
        "Programming, debugging, code-explanation specialist.",
        build_coder_agent,
    )
    reg.register(
        "summarizer",
        "Turns free-form text into structured JSON summaries.",
        build_summarizer_agent,
    )
    reg.register(
        "compactor",
        "Compresses long conversation history into a plain-text context snapshot.",
        build_compactor_agent,
    )
    return reg
