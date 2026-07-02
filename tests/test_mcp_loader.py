"""Tests for `ragent.mcp.loader.load_mcp_config`."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest

from ragent.errors import ConfigError
from ragent.mcp.loader import load_mcp_config


def _write(path: Path, body: str) -> Path:
    path.write_text(dedent(body).strip() + "\n", encoding="utf-8")
    return path


def test_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_mcp_config(tmp_path / "nope.toml") == []


def test_parses_full_entry(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "mcp.toml",
        """
        [[servers]]
        name = "filesystem"
        command = "npx"
        args = ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
        env = { NODE_OPTIONS = "--max-old-space-size=512" }
        cwd = "/tmp"
        enabled = false
        cache_tools = false
        connect_timeout_seconds = 12.5
        """,
    )
    configs = load_mcp_config(path)
    assert len(configs) == 1
    cfg = configs[0]
    assert cfg.name == "filesystem"
    assert cfg.command == "npx"
    assert cfg.args == ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
    assert cfg.env == {"NODE_OPTIONS": "--max-old-space-size=512"}
    assert cfg.cwd == "/tmp"
    assert cfg.enabled is False
    assert cfg.cache_tools is False
    assert cfg.connect_timeout_seconds == 12.5


def test_multiple_servers(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "mcp.toml",
        """
        [[servers]]
        name = "a"
        command = "cmd-a"

        [[servers]]
        name = "b"
        command = "cmd-b"
        args = ["--flag"]
        """,
    )
    configs = load_mcp_config(path)
    assert [c.name for c in configs] == ["a", "b"]
    assert configs[1].args == ["--flag"]


def test_missing_name_raises_config_error(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "mcp.toml",
        """
        [[servers]]
        command = "cmd"
        """,
    )
    with pytest.raises(ConfigError, match="missing string `name`"):
        load_mcp_config(path)


def test_missing_command_raises(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "mcp.toml",
        """
        [[servers]]
        name = "srv"
        """,
    )
    with pytest.raises(ConfigError, match="missing string `command`"):
        load_mcp_config(path)


def test_args_type_check(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "mcp.toml",
        """
        [[servers]]
        name = "srv"
        command = "cmd"
        args = [1, 2]
        """,
    )
    with pytest.raises(ConfigError, match="args must be a list of strings"):
        load_mcp_config(path)


def test_bad_toml_raises_config_error(tmp_path: Path) -> None:
    path = tmp_path / "mcp.toml"
    path.write_text("this is [not valid = toml", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_mcp_config(path)


def test_top_level_not_array_raises(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "mcp.toml",
        """
        servers = "oops"
        """,
    )
    with pytest.raises(ConfigError, match="must be an array"):
        load_mcp_config(path)
