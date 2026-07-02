"""Approval prompts for tool calls that require user consent (M6).

Two flavours:

- ``interactive_approver`` — blocking y/N in the REPL. Uses prompt_toolkit
  so it composes with `patch_stdout` (no double-echo, no ghost prompt when
  streaming panels are in flight).
- ``static_approver`` — always-yes or always-no, for non-tty contexts
  (``ragent run --json``, tests, CI).

Both match the ``Approver`` contract from ``ragent.cli.turn``:
``(tool_name: str, args_repr: str) -> bool``.

We deliberately keep this small: the y/N loop is the only piece of UX the
audit trail cares about. Fancier flows (always-allow, session-scoped
allowlist) can layer on top later without changing the contract.
"""

from __future__ import annotations

from collections.abc import Callable

from prompt_toolkit import prompt as pt_prompt

from ragent.cli.render import render_approval_prompt

Approver = Callable[[str, str], bool]


def interactive_approver(tool_name: str, args_repr: str) -> bool:
    """Render a Rich panel + blocking y/N. Default: N.

    Any input that doesn't start with 'y' (case-insensitive) is a deny.
    Ctrl+C / Ctrl+D at the prompt also count as deny — safer than
    surfacing an exception up through the SDK's approval flow.
    """
    render_approval_prompt(tool_name, args_repr)
    try:
        answer = pt_prompt("approve? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.startswith("y")


def static_approver(default_allow: bool) -> Approver:
    """Return an approver that always answers the same way.

    Use ``static_approver(False)`` for non-interactive contexts where a
    prompt would deadlock. ``True`` is intended for tests only — CLI
    callers should never expose "always allow" without a --yes flag.
    """

    def _approver(tool_name: str, args_repr: str) -> bool:  # noqa: ARG001
        return default_allow

    return _approver


__all__ = ["Approver", "interactive_approver", "static_approver"]
