"""Tests for `ragent.logging.configure_logging`."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import structlog

from ragent import logging as ragent_logging
from ragent.logging import configure_logging, get_logger


def _reset() -> None:
    """Force reconfiguration for the next test."""
    ragent_logging._CONFIGURED = False
    logging.getLogger().handlers.clear()
    structlog.reset_defaults()


def test_writes_json_lines(tmp_path: Path) -> None:
    _reset()
    log_file = tmp_path / "ragent.log"
    configure_logging(log_path=log_file)
    log = get_logger("test")
    log.info("hello", session_id="s-1", tool="now")
    logging.shutdown()

    lines = [ln for ln in log_file.read_text(encoding="utf-8").splitlines() if ln]
    assert lines, "no log lines written"
    payload = json.loads(lines[-1])
    assert payload["event"] == "hello"
    assert payload["session_id"] == "s-1"
    assert payload["tool"] == "now"
    assert payload["level"] == "info"
    assert payload["ts"].endswith("+00:00")


def test_configure_is_idempotent(tmp_path: Path) -> None:
    _reset()
    log_file = tmp_path / "ragent.log"
    configure_logging(log_path=log_file)
    # A second call must not add handlers or reconfigure.
    handlers_before = list(logging.getLogger().handlers)
    configure_logging(log_path=tmp_path / "other.log")
    handlers_after = list(logging.getLogger().handlers)
    assert handlers_before == handlers_after


def test_respects_env_level(monkeypatch, tmp_path: Path) -> None:
    _reset()
    monkeypatch.setenv("RAGENT_LOG_LEVEL", "WARNING")
    log_file = tmp_path / "ragent.log"
    configure_logging(log_path=log_file)
    log = get_logger("test")
    log.info("noisy_info", detail=1)  # should be filtered
    log.warning("loud", detail=2)  # should pass
    logging.shutdown()

    lines = [ln for ln in log_file.read_text(encoding="utf-8").splitlines() if ln]
    events = [json.loads(ln)["event"] for ln in lines]
    assert "loud" in events
    assert "noisy_info" not in events
