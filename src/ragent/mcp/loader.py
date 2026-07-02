"""Config-driven loader for MCP stdio servers.

Config format: TOML at `settings.mcp_config_path()` (default `~/.ragent/mcp.toml`).

Example:

    # ~/.ragent/mcp.toml
    [[servers]]
    name = "filesystem"
    command = "npx"
    args = ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
    # optional:
    # env = { NODE_OPTIONS = "--max-old-space-size=512" }
    # cwd = "/tmp"
    # enabled = false      # skip loading this one
    # cache_tools = true   # cache tools list per SDK

The loader is intentionally minimal — only stdio transport, only a fixed set of
fields. Anything more exotic can be added when a real use case shows up.
"""

from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomllib
from agents.mcp import MCPServerStdio, MCPServerStdioParams

from ragent.errors import ConfigError, MCPError
from ragent.logging import get_logger

_log = get_logger("ragent.mcp")


@dataclass
class MCPServerConfig:
    """Normalized MCP server config parsed from TOML."""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    enabled: bool = True
    cache_tools: bool = True
    # Seconds to wait for the server to answer the initial handshake.
    # Defaults generously since npx-launched servers may need to fetch packages.
    connect_timeout_seconds: float = 60.0


def load_mcp_config(path: Path) -> list[MCPServerConfig]:
    """Parse the MCP TOML config into a list of `MCPServerConfig`.

    Returns an empty list if the file doesn't exist. Raises `ConfigError` on
    schema violations so misconfiguration surfaces early instead of silently
    running with fewer servers than expected.
    """
    if not path.exists():
        return []
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: invalid TOML: {exc}") from exc

    raw_servers = data.get("servers", [])
    if not isinstance(raw_servers, list):
        raise ConfigError(f"{path}: top-level `servers` must be an array of tables")

    out: list[MCPServerConfig] = []
    for i, entry in enumerate(raw_servers):
        if not isinstance(entry, dict):
            raise ConfigError(f"{path}: servers[{i}] must be a table")
        name = entry.get("name")
        command = entry.get("command")
        if not isinstance(name, str) or not name:
            raise ConfigError(f"{path}: servers[{i}] missing string `name`")
        if not isinstance(command, str) or not command:
            raise ConfigError(f"{path}: servers[{i}] missing string `command`")

        args = entry.get("args", [])
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ConfigError(f"{path}: servers[{i}].args must be a list of strings")

        env = entry.get("env", {})
        if not isinstance(env, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in env.items()
        ):
            raise ConfigError(f"{path}: servers[{i}].env must be a table of string->string")

        cwd = entry.get("cwd")
        if cwd is not None and not isinstance(cwd, str):
            raise ConfigError(f"{path}: servers[{i}].cwd must be a string")

        out.append(
            MCPServerConfig(
                name=name,
                command=command,
                args=list(args),
                env=dict(env),
                cwd=cwd,
                enabled=bool(entry.get("enabled", True)),
                cache_tools=bool(entry.get("cache_tools", True)),
                connect_timeout_seconds=float(entry.get("connect_timeout_seconds", 60.0)),
            )
        )
    return out


def _to_stdio_params(cfg: MCPServerConfig) -> MCPServerStdioParams:
    params: dict[str, Any] = {"command": cfg.command}
    if cfg.args:
        params["args"] = cfg.args
    if cfg.env:
        params["env"] = cfg.env
    if cfg.cwd:
        params["cwd"] = cfg.cwd
    return params  # type: ignore[return-value]


class MCPServerBundle:
    """Async context manager owning connected MCP server instances.

    Usage:
        async with MCPServerBundle(configs) as bundle:
            agent = Agent(..., mcp_servers=bundle.servers)
            ...

    Ensures every server is `connect()`-ed on entry and `cleanup()`-ed on exit,
    even if one connection fails partway through.
    """

    def __init__(self, configs: list[MCPServerConfig]):
        self._configs = [c for c in configs if c.enabled]
        self._stack = AsyncExitStack()
        self.servers: list[MCPServerStdio] = []

    async def __aenter__(self) -> MCPServerBundle:
        await self._stack.__aenter__()
        for cfg in self._configs:
            server = MCPServerStdio(
                params=_to_stdio_params(cfg),
                name=cfg.name,
                cache_tools_list=cfg.cache_tools,
                client_session_timeout_seconds=cfg.connect_timeout_seconds,
            )
            try:
                await server.connect()
            except Exception as exc:  # noqa: BLE001 — reraise as classified error
                _log.error(
                    "mcp.connect_failed",
                    server=cfg.name,
                    command=cfg.command,
                    error=type(exc).__name__,
                    detail=str(exc),
                )
                await self._stack.__aexit__(type(exc), exc, exc.__traceback__)
                raise MCPError(
                    f"failed to connect MCP server '{cfg.name}' (command={cfg.command}): {exc}"
                ) from exc
            self._stack.push_async_callback(server.cleanup)
            self.servers.append(server)
            _log.info("mcp.connected", server=cfg.name)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self._stack.__aexit__(exc_type, exc, tb)
        self.servers = []


def open_mcp_servers(configs: list[MCPServerConfig]) -> MCPServerBundle:
    """Return an async context manager that connects the given MCP servers."""
    return MCPServerBundle(configs)
