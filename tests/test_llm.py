"""Tests for async GeminiResponder memory management and error handling."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from google.genai import errors, types

from shiraj_ai.config import Settings
from shiraj_ai.llm import GeminiResponder


def _make_settings(
    *,
    max_history_turns: int = 2,
    fallback_models: tuple[str, ...] = (),
    thinking_level: str = "low",
) -> Settings:
    return Settings(
        discord_token="discord-tok",
        gemini_api_key="gemini-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_models=fallback_models,
        gemini_thinking_level=thinking_level,  # type: ignore[arg-type]
        gemini_temperature=0.8,
        max_history_turns=max_history_turns,
        system_instruction="You are Shiraj, son of Miraj.",
    )


def _make_mock_client(replies: list[object]) -> MagicMock:
    queue = list(replies)

    async def fake_generate_content(**kwargs: object) -> SimpleNamespace:
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(text=item)

    client = MagicMock()
    client.aio = MagicMock()
    client.aio.models = MagicMock()
    client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)
    client.aio.aclose = AsyncMock()
    return client


async def test_generate_reply_passes_config_and_retains_bounded_history() -> None:
    client = _make_mock_client(["yo first!", "yo second!", "yo third!"])
    responder = GeminiResponder(_make_settings(max_history_turns=2), client=client)

    r1 = await responder.generate_reply("channel:1", "Sakeeb: hey")
    r2 = await responder.generate_reply("channel:1", "Sakeeb: remember me?")
    r3 = await responder.generate_reply("channel:1", "Sakeeb: third turn")

    assert (r1, r2, r3) == ("yo first!", "yo second!", "yo third!")
    assert responder.active_turns("channel:1") == 2

    third_call = client.aio.models.generate_content.call_args_list[2].kwargs
    assert third_call["model"] == "gemini-3.5-flash-lite"
    assert "PRIORITY RULES" in third_call["config"].system_instruction
    assert "You are Shiraj, son of Miraj." in third_call["config"].system_instruction
    assert third_call["config"].thinking_config.thinking_level == types.ThinkingLevel.LOW
    # 2 retained turns (4 messages) + current user turn (1 message)
    assert len(third_call["contents"]) == 5
    assert third_call["contents"][-1].parts[0].text == "Sakeeb: third turn"


async def test_anti_loop_injects_transient_hint_without_polluting_history() -> None:
    client = _make_mock_client(["alpha beta", "beta gamma", "fair point, what do you mean?"])
    responder = GeminiResponder(_make_settings(max_history_turns=3), client=client)

    await responder.generate_reply("channel:1", "Sakeeb: hey")
    await responder.generate_reply("channel:1", "Sakeeb: what?")
    await responder.generate_reply("channel:1", "Sakeeb: why?")

    third_call = client.aio.models.generate_content.call_args_list[2].kwargs
    outbound_text = third_call["contents"][-1].parts[0].text
    assert "Sakeeb: why?" in outbound_text
    assert "avoid reusing recent words: beta" in outbound_text

    # Stored user history must stay clean without the transient style note
    stored_texts = [
        item.parts[0].text for item in responder._histories["channel:1"] if item.role == "user"
    ]
    assert stored_texts == ["Sakeeb: hey", "Sakeeb: what?", "Sakeeb: why?"]


async def test_reset_history_clears_only_target_context() -> None:
    client = _make_mock_client(["reply a", "reply b"])
    responder = GeminiResponder(_make_settings(), client=client)

    await responder.generate_reply("channel:1", "hi")
    await responder.generate_reply("dm:99", "secret hi")

    assert await responder.reset_history("channel:1") is True
    assert await responder.reset_history("channel:1") is False
    assert responder.active_turns("channel:1") == 0
    assert responder.active_turns("dm:99") == 1


async def test_api_error_429_and_empty_reply_do_not_pollute_history() -> None:
    rate_limit = errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED"}})
    client = _make_mock_client(["first ok", rate_limit, "   "])
    responder = GeminiResponder(_make_settings(), client=client)

    ok = await responder.generate_reply("channel:1", "hello")
    limited = await responder.generate_reply("channel:1", "spam")
    blank = await responder.generate_reply("channel:1", "empty")

    assert ok == "first ok"
    assert "rate limit" in limited.lower()
    assert "blank" in blank.lower()
    assert responder.active_turns("channel:1") == 1


async def test_transient_503_and_404_fall_back_through_chain_and_clamp_minimal() -> None:
    overloaded = errors.ServerError(503, {"error": {"message": "UNAVAILABLE"}})
    missing = errors.ClientError(404, {"error": {"message": "NOT_FOUND"}})
    client = _make_mock_client([overloaded, missing, "gemini-3.6-flash worked!"])
    responder = GeminiResponder(
        _make_settings(
            fallback_models=(
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-3.1-flash-lite",
                "gemini-3-flash-preview",
            ),
            thinking_level="minimal",
        ),
        client=client,
        retry_delay_seconds=0.0,
    )

    reply = await responder.generate_reply("channel:1", "yo?")
    assert reply == "gemini-3.6-flash worked!"
    assert responder.active_turns("channel:1") == 1

    calls = client.aio.models.generate_content.call_args_list
    assert calls[0].kwargs["model"] == "gemini-3.5-flash-lite"
    assert calls[0].kwargs["config"].thinking_config.thinking_level == types.ThinkingLevel.MINIMAL
    assert calls[1].kwargs["model"] == "gemini-3.8-flash"
    assert calls[1].kwargs["config"].thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert calls[2].kwargs["model"] == "gemini-3.6-flash"
    assert calls[2].kwargs["config"].thinking_config.thinking_level == types.ThinkingLevel.LOW


async def test_503_without_fallback_returns_friendly_overload_message() -> None:
    overloaded = errors.ServerError(503, {"error": {"message": "UNAVAILABLE"}})
    client = _make_mock_client([overloaded])
    responder = GeminiResponder(
        _make_settings(fallback_models=()),
        client=client,
        retry_delay_seconds=0.0,
    )

    reply = await responder.generate_reply("channel:1", "yo?")
    assert "high demand" in reply.lower()
    assert responder.active_turns("channel:1") == 0


async def test_aclose_closes_async_client() -> None:
    client = _make_mock_client([])
    responder = GeminiResponder(_make_settings(), client=client)
    await responder.aclose()
    client.aio.aclose.assert_awaited_once()
