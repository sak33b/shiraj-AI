"""Tests for `.env` loading, validation, and persona resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from shiraj_ai.config import DEFAULT_SYSTEM_INSTRUCTION, load_settings


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = (
        "DISCORD_TOKEN",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_FALLBACK_MODELS",
        "GEMINI_FALLBACK_MODEL",
        "GEMINI_THINKING_LEVEL",
        "GEMINI_TEMPERATURE",
        "MAX_HISTORY_TURNS",
        "DISCORD_CHANNEL_NAME",
        "DISCORD_CHANNEL_ID",
        "DISCORD_GUILD_ID",
        "ENABLE_MESSAGE_CONTENT_INTENT",
        "ENABLE_USER_INSTALL",
        "PERSONA_FILE",
        "SYSTEM_INSTRUCTION",
    )
    for key in keys:
        monkeypatch.delenv(key, raising=False)


def test_load_settings_requires_tokens(clean_env: None, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="DISCORD_TOKEN"):
        load_settings(base_dir=tmp_path, load_env_file=False)


def test_load_settings_reads_dotenv_and_persona_precedence(
    clean_env: None,
    tmp_path: Path,
) -> None:
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "\n".join(
            [
                "DISCORD_TOKEN=discord-test-token",
                "GEMINI_API_KEY=gemini-test-key",
                "GEMINI_THINKING_LEVEL=HIGH",
                "MAX_HISTORY_TURNS=8",
                "DISCORD_CHANNEL_ID=123456789",
                "ENABLE_MESSAGE_CONTENT_INTENT=false",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "persona.example.md").write_text("example persona", encoding="utf-8")
    (tmp_path / "persona.md").write_text("custom shiraj persona", encoding="utf-8")

    settings = load_settings(base_dir=tmp_path, dotenv_path=dotenv_file)

    assert settings.discord_token == "discord-test-token"
    assert settings.gemini_api_key == "gemini-test-key"
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.gemini_fallback_models == (
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    )
    assert settings.gemini_thinking_level == "high"
    assert settings.max_history_turns == 8
    assert settings.discord_channel_name == "talk_with_shiraj"
    assert settings.discord_channel_id == 123456789
    assert settings.enable_message_content_intent is False
    assert settings.enable_user_install is False
    assert settings.system_instruction == "custom shiraj persona"
    assert settings.persona_source == "persona.md"


def test_persona_falls_back_to_example_and_default(
    clean_env: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DISCORD_TOKEN", "tok")
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    (tmp_path / "persona.example.md").write_text("example shiraj", encoding="utf-8")

    settings = load_settings(base_dir=tmp_path, load_env_file=False)
    assert settings.system_instruction == "example shiraj"
    assert settings.persona_source == "persona.example.md"

    (tmp_path / "persona.example.md").unlink()
    settings_default = load_settings(base_dir=tmp_path, load_env_file=False)
    assert settings_default.system_instruction == DEFAULT_SYSTEM_INSTRUCTION
    assert settings_default.persona_source == "built-in default"


def test_system_instruction_env_overrides_persona_file(
    clean_env: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DISCORD_TOKEN", "tok")
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setenv("SYSTEM_INSTRUCTION", "inline override prompt")
    (tmp_path / "persona.md").write_text("file prompt", encoding="utf-8")

    settings = load_settings(base_dir=tmp_path, load_env_file=False)
    assert settings.system_instruction == "inline override prompt"
    assert settings.persona_source == "SYSTEM_INSTRUCTION"


def test_rejects_invalid_thinking_level(
    clean_env: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DISCORD_TOKEN", "tok")
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "xhigh")

    with pytest.raises(ValueError, match="GEMINI_THINKING_LEVEL"):
        load_settings(base_dir=tmp_path, load_env_file=False)


def test_accepts_minimal_thinking_level(
    clean_env: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DISCORD_TOKEN", "tok")
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "minimal")

    settings = load_settings(base_dir=tmp_path, load_env_file=False)
    assert settings.gemini_thinking_level == "minimal"


def test_fallback_model_can_be_disabled(
    clean_env: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DISCORD_TOKEN", "tok")
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "none")

    settings = load_settings(base_dir=tmp_path, load_env_file=False)
    assert settings.gemini_fallback_models == ()
    assert settings.max_history_turns == 10
