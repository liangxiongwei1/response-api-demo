"""Shared pytest fixtures.

Rule of thumb: NEVER touch the real gateway from tests. Fixtures below build a
tmp-scoped `Settings` and stub anything network-facing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ragent.config.settings import Settings


@pytest.fixture
def tmp_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate ~/.ragent inside `tmp_path`."""
    home = tmp_path / "ragent-home"
    home.mkdir()
    monkeypatch.setenv("RAGENT_HOME", str(home))
    # Reset cached Settings so the new env var takes effect on next access.
    from ragent.config import settings as settings_mod

    settings_mod.get_settings.cache_clear()
    return home


@pytest.fixture
def settings(tmp_home: Path) -> Settings:
    """Return a Settings pointing at a tmp home directory."""
    return Settings(ragent_home=tmp_home, openai_api_key="sk-test")
