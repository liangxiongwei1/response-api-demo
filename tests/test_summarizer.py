"""Tests for `ragent.agents.summarizer.parse_summary`."""

from __future__ import annotations

import pytest

from ragent.agents.summarizer import SummaryResult, parse_summary

_VALID_JSON = """
{
  "title": "News",
  "summary": "A short summary.",
  "key_points": ["one", "two", "three"],
  "sentiment": "positive",
  "language": "en"
}
"""


def test_parses_clean_json() -> None:
    result = parse_summary(_VALID_JSON)
    assert isinstance(result, SummaryResult)
    assert result.title == "News"
    assert result.key_points == ["one", "two", "three"]
    assert result.sentiment == "positive"
    assert result.language == "en"


def test_strips_markdown_fences() -> None:
    fenced = f"```json\n{_VALID_JSON.strip()}\n```"
    result = parse_summary(fenced)
    assert result.title == "News"


def test_extracts_object_from_surrounding_prose() -> None:
    noisy = f"Here is your summary:\n{_VALID_JSON.strip()}\nThanks!"
    result = parse_summary(noisy)
    assert result.title == "News"


def test_invalid_json_raises_value_error() -> None:
    with pytest.raises(ValueError, match="did not return valid JSON"):
        parse_summary("this is definitely not json")


def test_missing_required_field_raises() -> None:
    with pytest.raises(ValueError, match="failed schema validation"):
        parse_summary('{"title": "x"}')
