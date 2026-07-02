"""ragent-specific exception hierarchy.

Kept intentionally small: we don't need Java-grade granularity, we just want
enough classification for the REPL to render helpful error panels instead of
raw tracebacks. Anything unclassified stays as a plain `Exception` and gets
rendered as an unexpected error with hint to enable `RAGENT_WIRE_LOG=1`.
"""

from __future__ import annotations


class RagentError(Exception):
    """Base class for all ragent-raised errors."""


class ConfigError(RagentError):
    """Malformed configuration (settings, MCP TOML, ...)."""


class GatewayError(RagentError):
    """LLM gateway / OpenAI API returned an error or was unreachable."""


class MCPError(RagentError):
    """MCP server failed to start, connect, or answer."""


class SessionError(RagentError):
    """Session storage failure (SQLite disk / corrupt DB / etc.)."""
