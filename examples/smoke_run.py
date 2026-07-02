"""Smoke test: `ragent run` non-interactive one-shot flavours.

Exercises three code paths end-to-end against the real gateway:
  1) default streaming to stdout
  2) --json machine-readable payload
  3) --session <id> persisting so `sessions list` sees it

Requires a valid .env (OPENAI_API_KEY + gateway).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAGENT = ROOT / ".venv" / "bin" / "ragent"


def _run(*args: str, input_: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(RAGENT), *args],
        capture_output=True,
        text=True,
        input=input_,
        cwd=str(ROOT),
        check=False,
    )


def _print_result(label: str, cp: subprocess.CompletedProcess[str]) -> None:
    print(f"\n===== {label} (exit={cp.returncode}) =====")
    if cp.stdout:
        print("[stdout]")
        print(cp.stdout.rstrip())
    if cp.stderr:
        print("[stderr]")
        print(cp.stderr.rstrip())


def main() -> None:
    # 1) Streaming (default) with a trivial task.
    r1 = _run("run", "用一句话解释什么是 SSE。", "--no-mcp")
    _print_result("stream default", r1)
    assert r1.returncode == 0, "streaming run should succeed"
    assert r1.stdout.strip(), "streaming run wrote nothing to stdout"

    # 2) --json payload.
    r2 = _run("run", "回复一个字：ok", "--json", "--no-mcp")
    _print_result("--json", r2)
    assert r2.returncode == 0
    payload = json.loads(r2.stdout.strip().splitlines()[-1])
    assert payload["agent"] == "chat"
    assert payload["persisted"] is False
    assert payload["duration_ms"] > 0
    # Tokens is best-effort: some gateways return None. If present, must be well-formed.
    if payload["tokens"] is not None:
        for k in ("input_tokens", "output_tokens", "total_tokens"):
            assert k in payload["tokens"]
    print(f"[ok] json final='{payload['final']}' tokens={payload['tokens']}")

    # 3) --session persistence: two runs sharing a session_id.
    sid = "smoke-run-1"
    # Wipe any leftovers from a previous smoke run.
    _run("sessions", "delete", sid)
    r3a = _run(
        "run",
        "记住：我最喜欢的水果是芒果。",
        "--session",
        sid,
        "--no-stream",
        "--no-mcp",
    )
    _print_result("--session turn 1", r3a)
    assert r3a.returncode == 0

    r3b = _run(
        "run",
        "我最喜欢的水果是什么？只回答水果名。",
        "--session",
        sid,
        "--no-stream",
        "--no-mcp",
    )
    _print_result("--session turn 2", r3b)
    assert r3b.returncode == 0
    # We're not asserting the LLM got the right answer (the gateway may not),
    # only that persistence plumbing didn't blow up and the session shows up.

    r4 = _run("sessions", "list")
    _print_result("sessions list", r4)
    assert sid in r4.stdout, "persisted session should be visible"

    # Clean up so re-runs stay deterministic.
    _run("sessions", "delete", sid)

    print("\n[ok] smoke_run.py all three flavours pass", file=sys.stderr)


if __name__ == "__main__":
    main()
