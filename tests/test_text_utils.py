"""Tests for Discord text parsing and 2,000-char chunking helpers."""

from __future__ import annotations

import pytest

from shiraj_ai.text_utils import chunk_message, parse_dm_prefix, strip_bot_mention


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ("", False)),
        ("   \n ", ("", False)),
        ("?", ("", True)),
        ("?hey shiraj", ("hey shiraj", True)),
        ("  ?  what's up  ", ("what's up", True)),
        ("yo miraj jr", ("yo miraj jr", False)),
    ],
)
def test_parse_dm_prefix_handles_empty_and_prefix(
    raw: str,
    expected: tuple[str, bool],
) -> None:
    assert parse_dm_prefix(raw) == expected


def test_strip_bot_mention_handles_nickname_and_standard_mentions() -> None:
    assert strip_bot_mention("<@12345> what's good?", 12345) == "what's good?"
    assert strip_bot_mention("<@!12345>   roast me", 12345) == "roast me"
    assert strip_bot_mention("<@12345>", 12345) == ""
    assert strip_bot_mention("yo <@!999> check this", 999) == "yo check this"


def test_chunk_message_respects_limit_and_boundaries() -> None:
    assert chunk_message("   ") == []
    assert chunk_message("hello world", limit=20) == ["hello world"]

    text = "alpha bravo charlie\n\ndelta echo foxtrot golf hotel"
    chunks = chunk_message(text, limit=25)
    assert chunks == ["alpha bravo charlie", "delta echo foxtrot golf", "hotel"]
    assert all(len(chunk) <= 25 for chunk in chunks)


def test_chunk_message_hard_splits_unbroken_tokens() -> None:
    chunks = chunk_message("a" * 45, limit=20)
    assert chunks == ["a" * 20, "a" * 20, "a" * 5]


def test_chunk_message_rejects_non_positive_limit() -> None:
    with pytest.raises(ValueError, match="limit"):
        chunk_message("hello", limit=0)
