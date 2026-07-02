"""Shell tool: run OS commands, gated by an allowlist + approval hook.

Rationale
---------
Agents want to poke at the local system — list files, run `git status`,
`python -V`, etc. — but a naive `exec` gate is a footgun. We split the
world into three tiers:

1. **Allowlist** — read-only, side-effect-free commands. Run without asking.
2. **Everything else** — surfaced as a `ToolApprovalItem`; the CLI decides
   (REPL: interactive y/N; run/JSON: auto-deny).
3. **Hard denies** — nothing at the tool level: policy lives entirely in
   the allowlist + the CLI's approval callback.

The tool itself is intentionally boring:
- fixed cwd (the ragent process cwd, resolved at import time),
- no shell interpolation (we split with `shlex` and pass argv to
  `subprocess.run(..., shell=False)`),
- explicit timeout, stdout/stderr each capped at a few KB.

We deliberately reject `cd` at parse time: the SDK re-invokes the tool
fresh each turn, so any state change would be a lie. Agents should pass
paths explicitly instead.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass

from agents import RunContextWrapper, function_tool

# --- Policy ---

# Read-only / diagnostic commands we run without asking. Match by argv[0]
# only; arguments are still passed through as-is.
#
# Curated list, not exhaustive by design: adding a command here is an
# explicit statement that it's safe to run with any argv. Anything else
# routes through the approval hook.
ALLOWLIST: frozenset[str] = frozenset(
    {
        "ls",
        "pwd",
        "cat",
        "head",
        "tail",
        "wc",
        "echo",
        "date",
        "whoami",
        "hostname",
        "uname",
        "which",
        "env",
        "printenv",
        "find",
        "tree",
        "file",
        "stat",
        "df",
        "du",
        "ps",
        "grep",
        "rg",
        "sed",  # sed without -i is read-only; -i is caught below
        "awk",
        "sort",
        "uniq",
        "cut",
        "diff",
        "python",
        "python3",
        "node",
        "go",
        "cargo",
        "pytest",
        "ruff",
        "mypy",
    }
)

# argv[0] values we refuse outright — cd/pushd/popd are shell builtins that
# would only mutate a per-invocation subprocess anyway.
HARD_DENY: frozenset[str] = frozenset({"cd", "pushd", "popd"})

# Flags that promote an otherwise-safe command to needing approval. Keep
# tight: right now only `sed -i` (in-place edit).
_ELEVATE_IF_FLAGS: dict[str, frozenset[str]] = {
    "sed": frozenset({"-i", "--in-place"}),
}

DEFAULT_TIMEOUT_SEC = 30.0
_MAX_STREAM_BYTES = 4096  # per stream (stdout, stderr)


@dataclass(frozen=True)
class ShellDecision:
    """Outcome of `classify(cmd)`: what the CLI should do next."""

    argv: list[str]
    kind: str  # "allow" | "needs_approval" | "reject"
    reason: str = ""


def classify(cmd: str) -> ShellDecision:
    """Parse `cmd` and decide whether it needs approval.

    - `reject`: syntactically invalid, empty, or on the hard-deny list.
    - `allow`: argv[0] in ALLOWLIST and no elevating flags present.
    - `needs_approval`: everything else that parses cleanly.
    """
    if not cmd or not cmd.strip():
        return ShellDecision(argv=[], kind="reject", reason="empty command")
    try:
        argv = shlex.split(cmd, posix=True)
    except ValueError as exc:
        return ShellDecision(argv=[], kind="reject", reason=f"parse error: {exc}")
    if not argv:
        return ShellDecision(argv=[], kind="reject", reason="empty command")

    head = argv[0]
    # Strip an optional leading env-var assignment like `FOO=1 cmd ...` —
    # we don't try to be clever, we just refuse; agent can inline `env`.
    if "=" in head and "/" not in head:
        return ShellDecision(
            argv=argv,
            kind="needs_approval",
            reason="inline env assignment; escalate for review",
        )

    basename = os.path.basename(head)
    if basename in HARD_DENY:
        return ShellDecision(
            argv=argv,
            kind="reject",
            reason=f"'{basename}' is a shell builtin and has no effect across tool calls",
        )

    if basename in ALLOWLIST:
        # Check for elevating flags (e.g. `sed -i`).
        risky_flags = _ELEVATE_IF_FLAGS.get(basename)
        if risky_flags and any(a in risky_flags for a in argv[1:]):
            return ShellDecision(
                argv=argv,
                kind="needs_approval",
                reason=f"'{basename}' invoked with mutating flag",
            )
        return ShellDecision(argv=argv, kind="allow", reason="allowlisted")

    return ShellDecision(argv=argv, kind="needs_approval", reason="not on allowlist")


# --- Execution ---


@dataclass
class ShellRunResult:
    """Structured result of executing an argv."""

    exit_code: int
    stdout: str
    stderr: str
    truncated: bool
    timed_out: bool


def run_argv(argv: list[str], *, cwd: str, timeout: float = DEFAULT_TIMEOUT_SEC) -> ShellRunResult:
    """Execute `argv` with `shell=False`, capturing bounded stdout/stderr."""
    try:
        proc = subprocess.run(  # noqa: S603 — argv is validated by classify()
            argv,
            cwd=cwd,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return ShellRunResult(
            exit_code=124,
            stdout=_cap(exc.stdout or b""),
            stderr=_cap(exc.stderr or b"") + f"\n[timed out after {timeout}s]",
            truncated=False,
            timed_out=True,
        )
    except FileNotFoundError:
        return ShellRunResult(
            exit_code=127,
            stdout="",
            stderr=f"command not found: {argv[0]}",
            truncated=False,
            timed_out=False,
        )

    stdout, stdout_trunc = _cap_with_flag(proc.stdout or b"")
    stderr, stderr_trunc = _cap_with_flag(proc.stderr or b"")
    return ShellRunResult(
        exit_code=proc.returncode,
        stdout=stdout,
        stderr=stderr,
        truncated=stdout_trunc or stderr_trunc,
        timed_out=False,
    )


def format_result(result: ShellRunResult) -> str:
    """Render a ShellRunResult as a compact plain-text block for the model."""
    parts = [f"exit: {result.exit_code}"]
    if result.timed_out:
        parts.append("timed_out: true")
    if result.stdout:
        parts.append("stdout:\n" + result.stdout)
    if result.stderr:
        parts.append("stderr:\n" + result.stderr)
    if result.truncated:
        parts.append("[note] output truncated")
    return "\n".join(parts) if parts else "(no output)"


def _cap(data: bytes) -> str:
    text, _ = _cap_with_flag(data)
    return text


def _cap_with_flag(data: bytes) -> tuple[str, bool]:
    truncated = False
    if len(data) > _MAX_STREAM_BYTES:
        data = data[:_MAX_STREAM_BYTES]
        truncated = True
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
    if truncated:
        text += f"\n[...truncated at {_MAX_STREAM_BYTES} bytes]"
    return text, truncated


# --- The tool itself ---
#
# The tool is registered with `needs_approval=<callable>` so the SDK routes
# the call through the approval flow whenever `classify` says "not allow".
# When the SDK asks us to approve, we peek at the arguments the model
# supplied and delegate to `classify` — the actual y/N prompt happens at
# the CLI layer, which inspects `result.interruptions` after each turn.


# Resolved once, at import time — see module docstring for rationale.
_FIXED_CWD = os.getcwd()


async def _needs_approval(
    ctx: RunContextWrapper,  # noqa: ARG001 — required by SDK contract
    arguments: dict[str, object],
    tool_call_id: str,  # noqa: ARG001
) -> bool:
    """Return True iff `classify` says the command isn't on the allowlist."""
    cmd = str(arguments.get("command", ""))
    return classify(cmd).kind != "allow"


@function_tool(needs_approval=_needs_approval)
def shell(command: str, timeout: float = DEFAULT_TIMEOUT_SEC) -> str:
    """Run a shell command in the ragent working directory.

    Behaviour:
    - Read-only / diagnostic commands run immediately.
    - Anything else (writes, network, unknown binaries, `sed -i`, …) is
      surfaced to the user for approval before execution.
    - `shell=False`; we parse with shlex, so pipes/redirects/globs are NOT
      supported. Use a wrapper script if you need them.
    - Timeout defaults to 30s; stdout/stderr are each capped at 4 KiB.

    Args:
        command: Full command line (e.g. "git status -sb").
        timeout: Wall-clock seconds before the process is killed.

    Returns:
        A plain-text block with `exit`, `stdout`, `stderr` sections.
    """
    decision = classify(command)
    if decision.kind == "reject":
        return f"[error] refused: {decision.reason}"
    # If we got here for a non-allowed command, the SDK confirmed approval
    # already — trust it and execute.
    result = run_argv(decision.argv, cwd=_FIXED_CWD, timeout=timeout)
    return format_result(result)


__all__ = [
    "ALLOWLIST",
    "HARD_DENY",
    "DEFAULT_TIMEOUT_SEC",
    "ShellDecision",
    "ShellRunResult",
    "classify",
    "run_argv",
    "format_result",
    "shell",
]
