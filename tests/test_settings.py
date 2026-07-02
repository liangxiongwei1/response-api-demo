"""Tests for `ragent.config.settings`."""

from __future__ import annotations

from ragent.config.settings import Settings


def test_parse_extra_headers_empty() -> None:
    s = Settings(ragent_extra_headers="")
    assert s.parse_extra_headers() == {}


def test_parse_extra_headers_single() -> None:
    s = Settings(ragent_extra_headers="AIGC-USER: alice")
    assert s.parse_extra_headers() == {"AIGC-USER": "alice"}


def test_parse_extra_headers_multiple_trim_whitespace() -> None:
    s = Settings(ragent_extra_headers=" Foo : bar ,  X-Trace: 42 ")
    assert s.parse_extra_headers() == {"Foo": "bar", "X-Trace": "42"}


def test_parse_extra_headers_ignores_malformed() -> None:
    # Entry without a colon is skipped; entries with empty key or value skipped.
    s = Settings(ragent_extra_headers="bogus, : nothing, Good: yes,  : ")
    assert s.parse_extra_headers() == {"Good": "yes"}


def test_paths_are_derived_from_home(tmp_path):
    s = Settings(ragent_home=tmp_path)
    assert s.sessions_db_path() == tmp_path / "sessions.db"
    assert s.notes_dir() == tmp_path / "notes"
    assert s.mcp_config_path() == tmp_path / "mcp.toml"
    assert s.log_path() == tmp_path / "ragent.log"
