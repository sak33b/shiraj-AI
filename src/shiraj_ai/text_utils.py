"""Text parsing and chunking utilities for Discord messages."""

from __future__ import annotations

import re

DISCORD_MESSAGE_LIMIT = 2000


def parse_dm_prefix(content: str) -> tuple[str, bool]:
    """Strip a leading `?` DM trigger safely, returning `(prompt, is_private)`."""
    stripped = content.strip()
    if not stripped:
        return "", False
    if stripped.startswith("?"):
        return stripped[1:].strip(), True
    return stripped, False


def strip_bot_mention(content: str, bot_id: int) -> str:
    """Remove direct `<@id>` / `<@!id>` bot mentions from message content."""
    pattern = re.compile(rf"<@!?{bot_id}>\s*")
    return pattern.sub("", content).strip()


def _find_split_index(remaining: str, limit: int) -> int:
    min_preferred = limit // 2
    for separator in ("\n\n", "\n", " "):
        idx = remaining.rfind(separator, 0, limit + 1)
        if idx >= min_preferred:
            return idx + len(separator) if separator != " " else idx
    for separator in ("\n\n", "\n", " "):
        idx = remaining.rfind(separator, 0, limit + 1)
        if idx > 0:
            return idx + len(separator) if separator != " " else idx
    return limit


def chunk_message(text: str, limit: int = DISCORD_MESSAGE_LIMIT) -> list[str]:
    """Split text into chunks of at most `limit` characters along clean boundaries."""
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}.")

    remaining = text.strip()
    if not remaining:
        return []

    chunks: list[str] = []
    while len(remaining) > limit:
        split_at = _find_split_index(remaining, limit)
        head = remaining[:split_at].rstrip()
        if not head:
            head = remaining[:limit]
            split_at = limit
        chunks.append(head)
        remaining = remaining[split_at:].lstrip()

    if remaining:
        chunks.append(remaining)

    return chunks
