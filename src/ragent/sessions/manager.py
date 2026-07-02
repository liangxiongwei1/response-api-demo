"""Session persistence layer.

Thin wrapper over SDK's `SQLiteSession` that adds:
- centralised DB path resolution from Settings
- list / delete / export helpers that operate at the DB level

Design note: we intentionally keep this a simple facade. The SDK owns the
read/write path for individual messages; we only touch the DB directly for
management operations (list all sessions, delete, export as markdown).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from agents import SQLiteSession


class SessionInfo(NamedTuple):
    session_id: str
    created_at: str
    updated_at: str
    message_count: int


class SessionManager:
    """Manage on-disk SQLite-backed sessions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- Session lifecycle ----

    def open(self, session_id: str) -> SQLiteSession:
        """Open (or create) a session with the given id, backed by disk."""
        return SQLiteSession(session_id=session_id, db_path=str(self.db_path))

    def new_session_id(self, prefix: str = "s") -> str:
        """Generate a human-readable session id like `s-20260702-153012`."""
        return f"{prefix}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    # ---- DB-level queries ----

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _sessions_table_exists(self, conn: sqlite3.Connection) -> bool:
        return (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='agent_sessions'"
            ).fetchone()
            is not None
        )

    def latest_id(self) -> str | None:
        """Return the most-recently-updated session id, or None if DB is empty."""
        if not self.db_path.exists():
            return None
        with self._connect() as conn:
            if not self._sessions_table_exists(conn):
                return None
            row = conn.execute(
                "SELECT session_id FROM agent_sessions ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
        return row["session_id"] if row else None

    def exists(self, session_id: str) -> bool:
        """Whether a session id is present in the DB."""
        if not self.db_path.exists():
            return False
        with self._connect() as conn:
            if not self._sessions_table_exists(conn):
                return False
            row = conn.execute(
                "SELECT 1 FROM agent_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return row is not None

    def list(self) -> list[SessionInfo]:
        """List all sessions ordered by most-recently-updated first.

        Returns an empty list if the DB file does not exist yet.
        """
        if not self.db_path.exists():
            return []
        with self._connect() as conn:
            # Guard against a fresh DB where SDK tables haven't been created.
            has_sessions = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='agent_sessions'"
            ).fetchone()
            if not has_sessions:
                return []
            rows = conn.execute(
                """
                SELECT s.session_id,
                       s.created_at,
                       s.updated_at,
                       COALESCE(m.n, 0) AS message_count
                FROM agent_sessions s
                LEFT JOIN (
                    SELECT session_id, COUNT(*) AS n
                    FROM agent_messages
                    GROUP BY session_id
                ) m ON m.session_id = s.session_id
                ORDER BY s.updated_at DESC
                """
            ).fetchall()
        return [
            SessionInfo(
                session_id=r["session_id"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
                message_count=r["message_count"],
            )
            for r in rows
        ]

    def delete(self, session_id: str) -> bool:
        """Delete a session and its messages. Returns True if a row was removed."""
        if not self.db_path.exists():
            return False
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM agent_sessions WHERE session_id = ?", (session_id,))
            # ON DELETE CASCADE takes care of agent_messages; commit is implicit
            # via the context manager on success.
            return cur.rowcount > 0

    def export_markdown(self, session_id: str) -> str:
        """Render a session as Markdown for archival / sharing.

        Best-effort: message_data schema is SDK-owned and may vary across
        versions, so we render whatever `role` + `content` we can find.
        """
        if not self.db_path.exists():
            raise FileNotFoundError(f"No sessions DB at {self.db_path}")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT message_data
                FROM agent_messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()

        if not rows:
            return f"# Session `{session_id}`\n\n_(empty)_\n"

        lines: list[str] = [f"# Session `{session_id}`\n"]
        for row in rows:
            try:
                item = json.loads(row["message_data"])
            except (TypeError, json.JSONDecodeError):
                lines.append(f"```\n{row['message_data']}\n```\n")
                continue
            role = item.get("role") or item.get("type") or "item"
            text = _extract_text(item)
            lines.append(f"## {role}\n\n{text}\n")
        return "\n".join(lines)


def _extract_text(item: dict) -> str:
    """Pull a best-effort plaintext view out of a Responses input/output item."""
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            # Common shapes: {"type": "output_text"|"input_text", "text": "..."}
            text = part.get("text")
            if text:
                chunks.append(text)
        if chunks:
            return "\n".join(chunks)
    # Fall back to a compact JSON dump for tool calls / other items.
    return "```json\n" + json.dumps(item, ensure_ascii=False, indent=2) + "\n```"
