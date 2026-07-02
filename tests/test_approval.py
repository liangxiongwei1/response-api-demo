"""Tests for cli.approval helpers.

The interactive prompt is monkey-patched (we don't want a real TTY in
CI); we care that it returns True only on affirmative input and that
EOF/interrupt cleanly deny.
"""

from __future__ import annotations

import pytest

from ragent.cli import approval


def test_static_approver_true_always_yes() -> None:
    fn = approval.static_approver(True)
    assert fn("shell", "{}") is True
    assert fn("shell", "rm -rf /") is True


def test_static_approver_false_always_no() -> None:
    fn = approval.static_approver(False)
    assert fn("shell", "{}") is False


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("y", True),
        ("Y", True),
        ("yes", True),
        ("YES", True),
        ("yeah", True),  # anything starting with 'y'
        ("n", False),
        ("N", False),
        ("no", False),
        ("", False),  # bare Enter → deny
        ("maybe", False),
        (" y", False),  # not stripped case: leading space kills the 'y'-prefix
    ],
)
def test_interactive_approver_returns_expected(monkeypatch, answer: str, expected: bool) -> None:
    # `" y"` will be `.strip().lower()`-ed by the approver; we passed
    # a raw string here that the fake prompt returns as-is. `.strip()`
    # will turn " y" into "y", making the case identical to "y" → True.
    # Adjust the expected accordingly.
    if answer == " y":
        expected = True

    monkeypatch.setattr(approval, "render_approval_prompt", lambda *a, **k: None)
    monkeypatch.setattr(approval, "pt_prompt", lambda _prompt: answer)
    assert approval.interactive_approver("shell", '{"command": "ls"}') is expected


def test_interactive_approver_eof_denies(monkeypatch) -> None:
    def _raise_eof(prompt):
        raise EOFError

    monkeypatch.setattr(approval, "render_approval_prompt", lambda *a, **k: None)
    monkeypatch.setattr(approval, "pt_prompt", _raise_eof)
    assert approval.interactive_approver("shell", "{}") is False


def test_interactive_approver_keyboard_interrupt_denies(monkeypatch) -> None:
    def _raise_kbd(prompt):
        raise KeyboardInterrupt

    monkeypatch.setattr(approval, "render_approval_prompt", lambda *a, **k: None)
    monkeypatch.setattr(approval, "pt_prompt", _raise_kbd)
    assert approval.interactive_approver("shell", "{}") is False
