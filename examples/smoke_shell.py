"""Smoke test: shell tool + approval flow (M6) against the real gateway.

Three scenarios:

1) Allowlisted command runs immediately with no approval prompt.
2) Non-allowlisted command in ``--json`` mode is auto-denied (approver
   returns False), and the model is told to fall back gracefully.
3) Non-allowlisted command in ``--yes`` mode auto-approves and executes.

We ask the coder agent (it has the shell tool). Requires .env with a
working gateway.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAGENT = ROOT / ".venv" / "bin" / "ragent"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(RAGENT), *args],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        check=False,
    )


def _print(label: str, cp: subprocess.CompletedProcess[str]) -> None:
    print(f"\n===== {label} (exit={cp.returncode}) =====")
    if cp.stdout:
        print("[stdout]")
        print(cp.stdout.rstrip()[:2000])
    if cp.stderr:
        print("[stderr]")
        print(cp.stderr.rstrip()[:2000])


def main() -> None:
    # 1) Allowlisted: no approval expected.
    r1 = _run(
        "run",
        "用 shell 工具跑一下 `pwd`，把输出的最后一行原样告诉我。",
        "--agent",
        "coder",
        "--json",
        "--no-mcp",
    )
    _print("allowlisted pwd (json, no approval)", r1)
    assert r1.returncode == 0, "allowlisted call should succeed"
    payload = json.loads(r1.stdout.splitlines()[-1])
    assert payload["approvals_granted"] == 0, f"expected no approvals, got {payload}"
    assert payload["approvals_denied"] == 0
    assert payload["tool_calls"] >= 1, "shell should have been called"

    # 2) Non-allowlisted in JSON mode: auto-deny. Model should NOT call
    #    shell successfully and should tell the user it was denied.
    r2 = _run(
        "run",
        "用 shell 工具跑 `git status` 并告诉我结果。如果被拒绝就说明情况。",
        "--agent",
        "coder",
        "--json",
        "--no-mcp",
    )
    _print("non-allowlisted git status (json, auto-deny)", r2)
    assert r2.returncode == 0
    payload = json.loads(r2.stdout.splitlines()[-1])
    # Denials might be zero if the model never issued the call; that
    # would still be interesting to see, but assert the safer invariant:
    # no unapproved shell call should have run.
    print(
        "  → granted:",
        payload["approvals_granted"],
        "denied:",
        payload["approvals_denied"],
    )
    assert payload["approvals_granted"] == 0, "auto-deny mode leaked an approval"

    # 3) --yes: auto-approve. The command should run and we should see
    #    approvals_granted >= 1.
    r3 = _run(
        "run",
        "用 shell 工具跑 `git status` 并把首行结果原样告诉我。",
        "--agent",
        "coder",
        "--json",
        "--no-mcp",
        "--yes",
    )
    _print("non-allowlisted git status (json, --yes)", r3)
    assert r3.returncode == 0
    payload = json.loads(r3.stdout.splitlines()[-1])
    print(
        "  → granted:",
        payload["approvals_granted"],
        "denied:",
        payload["approvals_denied"],
        "tool_calls:",
        payload["tool_calls"],
    )
    # Model may still choose not to call the tool, but if it did the
    # approval should have been granted.
    assert payload["approvals_denied"] == 0, "--yes leaked a denial"

    print("\nOK — shell + approval smoke completed.")


if __name__ == "__main__":
    main()
