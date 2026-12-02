"""Unit tests for ShirajBot routing, prompt extraction, and Components V2 status."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord

from shiraj_ai.bot import ShirajBot, StatusLayout, format_user_prompt, resolve_context_key
from shiraj_ai.config import Settings


def _make_settings() -> Settings:
    return Settings(
        discord_token="discord-tok",
        gemini_api_key="gemini-key",
        discord_channel_name="talk_with_shiraj",
        persona_source="persona.md",
    )


def test_resolve_context_key_separates_dm_and_channels() -> None:
    user = SimpleNamespace(id=42)
    dm_channel = MagicMock(spec=discord.DMChannel)
    guild_channel = SimpleNamespace(id=777, name="talk_with_shiraj")

    assert resolve_context_key(dm_channel, user) == "dm:42"
    assert resolve_context_key(guild_channel, user, is_private=True) == "dm:42"
    assert resolve_context_key(guild_channel, user, is_private=False) == "channel:777"


def test_format_user_prompt_includes_reply_context() -> None:
    author = SimpleNamespace(display_name="Sakeeb")
    ref_author = SimpleNamespace(display_name="Miraj")
    ref_msg = MagicMock(spec=discord.Message)
    ref_msg.author = ref_author
    ref_msg.content = "sleep is optional"
    msg = SimpleNamespace(
        author=author,
        reference=SimpleNamespace(resolved=ref_msg),
    )

    formatted = format_user_prompt(msg, "no it isn't")
    assert '(replying to Miraj: "sleep is optional")' in formatted
    assert "Sakeeb: no it isn't" in formatted


async def test_extract_prompt_routes_configured_channel_mentions_and_dms() -> None:
    responder = MagicMock()
    responder.generate_reply = AsyncMock(return_value="ok")
    responder.active_turns = MagicMock(return_value=0)
    bot = ShirajBot(_make_settings(), responder)
    bot_user = MagicMock()
    bot_user.id = 999
    bot_user.mentioned_in = MagicMock(return_value=False)
    bot._connection.user = bot_user

    configured_channel = SimpleNamespace(id=1, name="talk_with_shiraj")
    other_channel = SimpleNamespace(id=2, name="general")
    dm_channel = MagicMock(spec=discord.DMChannel)

    empty_msg = SimpleNamespace(channel=configured_channel, content="", mention_everyone=False)
    assert bot._extract_prompt(empty_msg) is None

    dm_trigger = SimpleNamespace(channel=configured_channel, content="?hey", mention_everyone=False)
    assert bot._extract_prompt(dm_trigger) == ("hey", True)

    ignored = SimpleNamespace(channel=other_channel, content="hello", mention_everyone=False)
    assert bot._extract_prompt(ignored) is None

    bot_user.mentioned_in.return_value = True
    everyone_msg = SimpleNamespace(
        channel=other_channel,
        content="@everyone hey",
        mention_everyone=True,
    )
    assert bot._extract_prompt(everyone_msg) is None

    mentioned = SimpleNamespace(
        channel=other_channel,
        content="<@!999> roast me",
        mention_everyone=False,
    )
    assert bot._extract_prompt(mentioned) == ("roast me", False)

    dm_msg = SimpleNamespace(channel=dm_channel, content="yo shiraj", mention_everyone=False)
    assert bot._extract_prompt(dm_msg) == ("yo shiraj", False)


async def test_status_layout_instantiates_components_v2() -> None:
    layout = StatusLayout(_make_settings(), active_turns=3)
    assert len(layout.children) == 1
    assert isinstance(layout.children[0], discord.ui.Container)


def test_user_install_toggle_configures_tree_safely() -> None:
    responder = MagicMock()
    private_bot = ShirajBot(_make_settings(), responder)
    assert private_bot.tree.allowed_installs.user is False

    public_settings = Settings(
        discord_token="discord-tok",
        gemini_api_key="gemini-key",
        enable_user_install=True,
    )
    public_bot = ShirajBot(public_settings, responder)
    assert public_bot.tree.allowed_installs.user is True
    assert public_bot.tree.allowed_contexts.private_channel is True


async def test_fetch_ambient_context_reads_recent_messages_and_handles_forbidden() -> None:
    responder = MagicMock()
    bot = ShirajBot(_make_settings(), responder)
    bot._connection.user = SimpleNamespace(id=999)

    async def fake_history(**kwargs: object):
        for item in (
            SimpleNamespace(author=SimpleNamespace(display_name="Bob"), content="<@999> thoughts?"),
            SimpleNamespace(
                author=SimpleNamespace(display_name="Alice"), content="pizza vs burger"
            ),
        ):
            yield item

    general_channel = SimpleNamespace(id=55, name="general", history=fake_history)
    mention_msg = SimpleNamespace(channel=general_channel, reference=None)
    ambient = await bot._fetch_ambient_context(mention_msg)
    assert "(recent channel context:" in ambient
    assert ambient.index("Alice: pizza vs burger") < ambient.index("Bob: thoughts?")

    async def forbidden_history(**kwargs: object):
        raise discord.Forbidden(MagicMock(status=403), "Missing Access")
        yield  # pragma: no cover

    locked_channel = SimpleNamespace(id=56, name="locked", history=forbidden_history)
    locked_msg = SimpleNamespace(channel=locked_channel, reference=None)
    assert await bot._fetch_ambient_context(locked_msg) == ""
