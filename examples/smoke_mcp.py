"""Smoke test: load MCP filesystem server via TOML config, list its tools.

Requires: `npx` on PATH (Node.js). The @modelcontextprotocol/server-filesystem
package is fetched on demand.

This test focuses on the plumbing: config parsing, MCPServerBundle lifecycle,
and that the server exposes tools we can enumerate. It does NOT drive a full
agent turn (that would burn a lot of tokens); see docs/M3.md for guidance on
wiring MCP servers to an Agent.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from textwrap import dedent

from ragent.config import bootstrap
from ragent.mcp import load_mcp_config, open_mcp_servers


async def main() -> None:
    bootstrap()

    sandbox = Path("/tmp/ragent-mcp-smoke")
    sandbox.mkdir(exist_ok=True)
    (sandbox / "hello.txt").write_text("hello mcp\n", encoding="utf-8")

    toml_body = (
        dedent(
            f"""
        [[servers]]
        name = "filesystem"
        command = "npx"
        args = ["-y", "@modelcontextprotocol/server-filesystem", "{sandbox}"]
        """
        ).strip()
        + "\n"
    )

    with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as tmp:
        tmp.write(toml_body)
        cfg_path = Path(tmp.name)

    print(f"[cfg] {cfg_path}")
    print(toml_body)

    configs = load_mcp_config(cfg_path)
    print(f"[loaded] {len(configs)} server(s): {[c.name for c in configs]}")
    assert configs and configs[0].name == "filesystem"

    async with open_mcp_servers(configs) as bundle:
        print(f"[connected] {[s.name for s in bundle.servers]}")
        for server in bundle.servers:
            tools = await server.list_tools()
            names = [t.name for t in tools]
            print(f"[{server.name}] tools ({len(names)}): {names}")
            assert names, f"{server.name} exposed zero tools"

    print("[ok] MCP filesystem server loaded, connected, and enumerated tools")


if __name__ == "__main__":
    asyncio.run(main())
