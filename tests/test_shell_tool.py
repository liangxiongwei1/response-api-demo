"""Tests for ragent.tools.approved shell tool.

Focus is `classify` — the trust boundary — and `run_argv` (subprocess
wrapper). Actual approval flow through the SDK is exercised by
``test_turn.py::TestApprovalFlow`` (with a stub Runner).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ragent.tools.approved import (
    ALLOWLIST,
    HARD_DENY,
    ShellDecision,
    classify,
    format_result,
    run_argv,
    shell,
)

# --- classify -----------------------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        "ls",
        "ls -la",
        "pwd",
        "cat file.txt",
        "git status",  # not head=git, but git isn't in allowlist -> approval
    ],
)
def test_classify_allowlist_examples(cmd: str) -> None:
    """Sanity: canonical read-only commands classify as expected.

    Note `git status` still needs approval because `git` is not in the
    allowlist — anything mutating (`git push`, `git commit`) would
    otherwise slip through the same door. Better to prompt.
    """
    d = classify(cmd)
    if d.argv and d.argv[0] in ALLOWLIST:
        assert d.kind == "allow", d
    else:
        assert d.kind == "needs_approval", d


def test_classify_empty_command_rejected() -> None:
    assert classify("").kind == "reject"
    assert classify("   ").kind == "reject"


def test_classify_unparseable_command_rejected() -> None:
    # Unclosed quote — shlex.split raises ValueError.
    d = classify('echo "unterminated')
    assert d.kind == "reject"
    assert "parse error" in d.reason


def test_classify_hard_deny_cd() -> None:
    for b in HARD_DENY:
        d = classify(f"{b} /tmp")
        assert d.kind == "reject", b
        assert b in d.reason


def test_classify_absolute_path_uses_basename() -> None:
    """`/bin/ls` should still be recognised as `ls`."""
    d = classify("/bin/ls -la")
    assert d.kind == "allow"


def test_classify_sed_in_place_needs_approval() -> None:
    """Mutating flag on an allowlisted binary escalates to approval."""
    assert classify("sed s/a/b/ file").kind == "allow"
    assert classify("sed -i s/a/b/ file").kind == "needs_approval"
    assert classify("sed --in-place s/a/b/ file").kind == "needs_approval"


def test_classify_inline_env_var_escalates() -> None:
    assert classify("FOO=1 ls").kind == "needs_approval"


def test_classify_unknown_binary_needs_approval() -> None:
    d = classify("rm -rf /")
    assert d.kind == "needs_approval"
    assert "not on allowlist" in d.reason


def test_shell_decision_dataclass_frozen() -> None:
    d = ShellDecision(argv=["ls"], kind="allow")
    with pytest.raises((AttributeError, TypeError)):
        d.kind = "reject"  # type: ignore[misc]


# --- run_argv -----------------------------------------------------------


def test_run_argv_echo_success(tmp_path: Path) -> None:
    r = run_argv(["echo", "hello"], cwd=str(tmp_path))
    assert r.exit_code == 0
    assert r.stdout.strip() == "hello"
    assert r.stderr == ""
    assert not r.truncated
    assert not r.timed_out


def test_run_argv_nonzero_exit_captured(tmp_path: Path) -> None:
    # `false` exits with 1 on every POSIX system.
    r = run_argv(["false"], cwd=str(tmp_path))
    assert r.exit_code == 1


def test_run_argv_missing_binary_returns_127(tmp_path: Path) -> None:
    r = run_argv(["definitely-not-a-command-xyzzy"], cwd=str(tmp_path))
    assert r.exit_code == 127
    assert "command not found" in r.stderr


def test_run_argv_timeout(tmp_path: Path) -> None:
    r = run_argv(["sleep", "5"], cwd=str(tmp_path), timeout=0.2)
    assert r.timed_out
    assert r.exit_code == 124
    assert "timed out" in r.stderr


def test_run_argv_stdout_truncation(tmp_path: Path) -> None:
    # `yes` prints an infinite stream; we cap after a few KB.
    r = run_argv(["yes", "spam"], cwd=str(tmp_path), timeout=0.5)
    # Either timed out or truncated — both leave the flag set on stdout.
    assert r.truncated or r.timed_out
    # If we caught output at all, it's below the cap plus the marker.
    assert len(r.stdout) <= 4096 + 64


def test_run_argv_uses_cwd(tmp_path: Path) -> None:
    r = run_argv(["pwd"], cwd=str(tmp_path))
    assert r.exit_code == 0
    assert r.stdout.strip() == str(tmp_path)


# --- format_result ------------------------------------------------------


def test_format_result_composes_sections() -> None:
    from ragent.tools.approved import ShellRunResult

    text = format_result(
        ShellRunResult(
            exit_code=0,
            stdout="hi\n",
            stderr="",
            truncated=False,
            timed_out=False,
        )
    )
    assert "exit: 0" in text
    assert "stdout:" in text
    assert "stderr:" not in text  # empty stderr elided


def test_format_result_notes_truncation_and_timeout() -> None:
    from ragent.tools.approved import ShellRunResult

    text = format_result(
        ShellRunResult(
            exit_code=124,
            stdout="a" * 10,
            stderr="oops",
            truncated=True,
            timed_out=True,
        )
    )
    assert "timed_out: true" in text
    assert "truncated" in text
    assert "stderr:" in text


# --- Registration -------------------------------------------------------


def test_shell_tool_is_registered_with_needs_approval() -> None:
    """The FunctionTool wraps our function with a needs_approval callable.

    We can't easily exercise the callable through the SDK from a unit
    test (it wants a full RunContextWrapper), but we can assert the field
    is set to *something truthy* — either True or our callback.
    """
    assert getattr(shell, "needs_approval", False), "shell tool missing needs_approval"
