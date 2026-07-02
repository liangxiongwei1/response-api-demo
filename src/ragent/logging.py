"""Structured logging for ragent.

Design:
- JSON lines format, one event per line, machine-parseable.
- Default sink: `<ragent_home>/ragent.log`. Rotates by process — we do not
  cap file size on our own; use logrotate / journald if needed.
- REPL rendering is untouched: logs go to a file, not stderr, unless
  `RAGENT_LOG_CONSOLE=1` is set (useful for debugging).
- Level via `RAGENT_LOG_LEVEL` env var (DEBUG/INFO/WARNING/ERROR); default INFO.

Every event carries `ts` (ISO-8601, UTC) and `event` (the message). Callers
attach context via `logger.bind(session_id=..., agent=..., tool=...)` — the
REPL binds session_id + agent per turn, tools bind their own name.

Idempotent: `configure_logging()` is safe to call multiple times; it re-uses
the existing configuration if already set up.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import structlog
from structlog.types import EventDict, Processor

_CONFIGURED = False


def _add_iso_timestamp(_logger: object, _name: str, event_dict: EventDict) -> EventDict:
    """Overwrite/add `ts` with an ISO-8601 UTC timestamp."""
    # structlog's TimeStamper writes to `timestamp` by default; we rename for
    # brevity and consistency with log-analysis tooling.
    import datetime as _dt

    event_dict["ts"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")
    return event_dict


def _drop_color_message(_logger: object, _name: str, event_dict: EventDict) -> EventDict:
    """Remove the `color_message` key stdlib logging adds; not useful in JSON."""
    event_dict.pop("color_message", None)
    return event_dict


def configure_logging(log_path: Path | None = None) -> None:
    """Set up structlog + stdlib logging. Idempotent.

    Args:
        log_path: File to append JSON lines to. If None, disables file logging
            and only writes to stderr when RAGENT_LOG_CONSOLE=1.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True

    level_name = os.environ.get("RAGENT_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    handlers: list[logging.Handler] = []
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        file_handler.setLevel(level)
        handlers.append(file_handler)

    if os.environ.get("RAGENT_LOG_CONSOLE") == "1":
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setLevel(level)
        handlers.append(stream_handler)

    # If nothing else, still send to a null sink so warnings-of-warnings don't leak.
    if not handlers:
        handlers.append(logging.NullHandler())

    # Stdlib root config: structlog wraps the stdlib logger, so both `logging.*`
    # and `structlog.get_logger()` go through the same handlers.
    root = logging.getLogger()
    # Wipe any handlers that may have been attached by third-party libs (they
    # often default to stderr with a plain formatter and break our REPL).
    root.handlers.clear()
    root.setLevel(level)
    for h in handlers:
        h.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(h)

    # Silence libraries that log at INFO by default.
    for noisy in ("httpx", "httpcore", "openai", "openai.agents"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        _add_iso_timestamp,
        _drop_color_message,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer(ensure_ascii=False, sort_keys=True),
    ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = "ragent") -> structlog.stdlib.BoundLogger:
    """Return a bound logger. Safe to call before `configure_logging`."""
    return structlog.get_logger(name)
