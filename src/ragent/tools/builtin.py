"""Built-in local tools for the default chat agent.

All tools here are read-only or write-scoped to `settings.ragent_home` so they
are safe to expose without approval hooks. Riskier tools (shell, arbitrary FS
writes) will live under `ragent.tools.approved` in later milestones.
"""

from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

from agents import function_tool

from ragent.config.settings import get_settings

# --- Constants ---

_MAX_READ_BYTES = 64 * 1024  # 64 KiB cap to keep tool outputs bounded
_MAX_LIST_ENTRIES = 200
_SAFE_TITLE_RE = re.compile(r"[^\w\-\u4e00-\u9fff]+")


def _slugify(title: str) -> str:
    slug = _SAFE_TITLE_RE.sub("-", title.strip()).strip("-")
    return slug or "note"


# --- Tools ---


@function_tool
def now(timezone_offset_hours: int = 8) -> str:
    """Return the current date and time as an ISO-8601 string.

    Args:
        timezone_offset_hours: UTC offset in hours (default 8 for Asia/Shanghai).
    """
    tz = _dt.timezone(_dt.timedelta(hours=timezone_offset_hours))
    return _dt.datetime.now(tz).isoformat(timespec="seconds")


@function_tool
def save_note(title: str, content: str) -> str:
    """Save a Markdown note under `~/.ragent/notes/`.

    Args:
        title: Short title, used to derive the filename. Non-alphanumeric
            characters are replaced with '-'.
        content: Note body in Markdown.

    Returns:
        Absolute path of the file written.
    """
    settings = get_settings()
    notes_dir = settings.notes_dir()
    notes_dir.mkdir(parents=True, exist_ok=True)

    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = notes_dir / f"{stamp}-{_slugify(title)}.md"

    body = f"# {title}\n\n{content}\n"
    path.write_text(body, encoding="utf-8")
    return str(path)


@function_tool
def read_text_file(path: str, max_bytes: int = _MAX_READ_BYTES) -> str:
    """Read a UTF-8 text file from the local filesystem.

    Args:
        path: Absolute or user-relative (`~/...`) path to the file.
        max_bytes: Read at most this many bytes (default 65536). Content beyond
            the cap is truncated and a marker is appended.

    Returns:
        The file contents (possibly truncated).
    """
    p = Path(path).expanduser()
    if not p.exists():
        return f"[error] file not found: {p}"
    if not p.is_file():
        return f"[error] not a regular file: {p}"

    data = p.read_bytes()
    truncated = False
    if len(data) > max_bytes:
        data = data[:max_bytes]
        truncated = True
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")

    if truncated:
        text += f"\n\n[...truncated, showed first {max_bytes} bytes]"
    return text


@function_tool
def list_directory(path: str = ".") -> str:
    """List entries in a directory.

    Args:
        path: Directory to list. Supports `~` expansion. Defaults to CWD.

    Returns:
        One entry per line, with a trailing '/' for directories.
    """
    p = Path(path).expanduser()
    if not p.exists():
        return f"[error] directory not found: {p}"
    if not p.is_dir():
        return f"[error] not a directory: {p}"

    entries = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
    lines: list[str] = []
    for entry in entries[:_MAX_LIST_ENTRIES]:
        suffix = "/" if entry.is_dir() else ""
        lines.append(f"{entry.name}{suffix}")
    if len(entries) > _MAX_LIST_ENTRIES:
        lines.append(f"[...{len(entries) - _MAX_LIST_ENTRIES} more entries omitted]")
    return "\n".join(lines) if lines else "(empty)"


DEFAULT_TOOLS = [now, save_note, read_text_file, list_directory]
