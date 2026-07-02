"""Tests for `ragent.sessions.manager`."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ragent.sessions import SessionManager


@pytest.fixture
def manager(tmp_path: Path) -> SessionManager:
    return SessionManager(db_path=tmp_path / "sessions.db")


def test_new_session_id_is_timestamped(manager: SessionManager) -> None:
    sid = manager.new_session_id()
    assert sid.startswith("s-")
    # Format: s-YYYYMMDD-HHMMSS
    assert len(sid) == len("s-20260702-123456")


def test_exists_and_latest_id(manager: SessionManager) -> None:
    assert manager.exists("nope") is False
    assert manager.latest_id() is None

    async def _seed(sid: str, text: str) -> None:
        s = manager.open(sid)
        try:
            await s.add_items([{"role": "user", "content": text}])
        finally:
            s.close()

    asyncio.run(_seed("s-1", "hello"))
    assert manager.exists("s-1")
    assert manager.latest_id() == "s-1"


def test_list_returns_infos_in_recent_first_order(manager: SessionManager) -> None:
    import time

    async def _seed(sid: str, text: str) -> None:
        s = manager.open(sid)
        try:
            await s.add_items([{"role": "user", "content": text}])
        finally:
            s.close()

    asyncio.run(_seed("s-a", "one"))
    # `updated_at` is stored at second-granularity by the SDK, so we need at
    # least a 1-second gap to observe a stable ordering.
    time.sleep(1.1)
    asyncio.run(_seed("s-b", "two"))
    infos = manager.list()
    ids = [i.session_id for i in infos]
    assert set(ids) == {"s-a", "s-b"}
    # b was inserted last, should be first.
    assert ids[0] == "s-b"


def test_delete_removes_session(manager: SessionManager) -> None:
    async def _seed() -> None:
        s = manager.open("s-x")
        try:
            await s.add_items([{"role": "user", "content": "hi"}])
        finally:
            s.close()

    asyncio.run(_seed())
    assert manager.exists("s-x")
    assert manager.delete("s-x") is True
    assert manager.exists("s-x") is False
    # Deleting a non-existent session returns False.
    assert manager.delete("s-x") is False


def test_export_markdown_missing_session_raises(manager: SessionManager) -> None:
    with pytest.raises(FileNotFoundError):
        manager.export_markdown("s-nope")


def test_export_markdown_renders_transcript(manager: SessionManager) -> None:
    async def _seed() -> None:
        s = manager.open("s-md")
        try:
            await s.add_items(
                [
                    {"role": "user", "content": "ping"},
                    {"role": "assistant", "content": "pong"},
                ]
            )
        finally:
            s.close()

    asyncio.run(_seed())
    md = manager.export_markdown("s-md")
    assert "ping" in md
    assert "pong" in md
