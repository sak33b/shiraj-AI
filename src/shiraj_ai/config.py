"""Environment and persona configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from dotenv import load_dotenv

ThinkingLevelName = Literal["minimal", "low", "medium", "high"]
VALID_THINKING_LEVELS: tuple[ThinkingLevelName, ...] = ("minimal", "low", "medium", "high")

DEFAULT_SYSTEM_INSTRUCTION = (
    "You are Shiraj, the witty, playful son of Miraj, hanging out with friends on Discord. "
    "Reply naturally like a close friend in group chat—concise, casual, and expressive—without "
    "corporate AI disclaimers. Incoming messages include the speaker's display name (e.g., "
    "'Alex: ...'); address them naturally and never prefix your reply with 'Shiraj:'."
)

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _require_non_empty(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(
            f"Missing required environment variable '{name}'. "
            "Copy .env.example to .env and set your credentials."
        )
    return value


def _parse_optional_int(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable '{name}' must be an integer, got {raw!r}.") from exc


def _parse_bool(name: str, *, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(f"Environment variable '{name}' must be a boolean (true/false), got {raw!r}.")


def _parse_thinking_level(raw: str | None) -> ThinkingLevelName:
    normalized = (raw or "low").strip().lower()
    if normalized not in VALID_THINKING_LEVELS:
        valid = ", ".join(VALID_THINKING_LEVELS)
        raise ValueError(f"GEMINI_THINKING_LEVEL must be one of ({valid}), got {normalized!r}.")
    return cast(ThinkingLevelName, normalized)


def _parse_temperature(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 1.0
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"GEMINI_TEMPERATURE must be a number, got {raw!r}.") from exc
    if not 0.0 <= value <= 2.0:
        raise ValueError(f"GEMINI_TEMPERATURE must be between 0.0 and 2.0, got {value}.")
    return value


def _parse_positive_int(raw: str | None, *, default: int, name: str) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")
    return value


_DEFAULT_PRIMARY_MODEL = "gemini-3.5-flash-lite"
_DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
)


def _parse_fallback_models(
    raw_multi: str | None,
    raw_single: str | None,
    *,
    primary_model: str,
) -> tuple[str, ...]:
    raw = raw_multi if raw_multi is not None else raw_single
    if raw is None:
        candidates = _DEFAULT_FALLBACK_MODELS
    else:
        stripped = raw.strip()
        if not stripped or stripped.lower() in {"none", "off", "false"}:
            return ()
        candidates = tuple(part.strip() for part in stripped.split(",") if part.strip())

    seen: set[str] = {primary_model}
    unique: list[str] = []
    for model in candidates:
        if model not in seen:
            seen.add(model)
            unique.append(model)
    return tuple(unique)


def _load_persona(base_dir: Path) -> tuple[str, str]:
    explicit = os.getenv("SYSTEM_INSTRUCTION", "").strip()
    if explicit:
        return explicit, "SYSTEM_INSTRUCTION"

    persona_setting = os.getenv("PERSONA_FILE", "persona.md").strip() or "persona.md"
    configured_path = Path(persona_setting)
    if not configured_path.is_absolute():
        configured_path = base_dir / configured_path

    if configured_path.is_file():
        content = configured_path.read_text(encoding="utf-8").strip()
        if content:
            return content, configured_path.name

    fallback_example = base_dir / "persona.example.md"
    if fallback_example.is_file():
        content = fallback_example.read_text(encoding="utf-8").strip()
        if content:
            return content, fallback_example.name

    return DEFAULT_SYSTEM_INSTRUCTION, "built-in default"


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime configuration loaded from environment variables."""

    discord_token: str
    gemini_api_key: str
    gemini_model: str = _DEFAULT_PRIMARY_MODEL
    gemini_fallback_models: tuple[str, ...] = _DEFAULT_FALLBACK_MODELS
    gemini_thinking_level: ThinkingLevelName = "low"
    gemini_temperature: float = 1.0
    max_history_turns: int = 10
    discord_channel_name: str = "talk_with_shiraj"
    discord_channel_id: int | None = None
    discord_guild_id: int | None = None
    enable_message_content_intent: bool = True
    enable_user_install: bool = False
    system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION
    persona_source: str = "built-in default"


def load_settings(
    *,
    dotenv_path: Path | None = None,
    base_dir: Path | None = None,
    load_env_file: bool = True,
) -> Settings:
    """Load and validate application settings from `.env` and environment variables."""
    resolved_base = (base_dir or Path.cwd()).resolve()
    if load_env_file:
        load_dotenv(dotenv_path=dotenv_path or (resolved_base / ".env"), override=False)

    system_instruction, persona_source = _load_persona(resolved_base)

    primary_model = (
        os.getenv("GEMINI_MODEL", _DEFAULT_PRIMARY_MODEL).strip() or _DEFAULT_PRIMARY_MODEL
    )
    fallback_models = _parse_fallback_models(
        os.getenv("GEMINI_FALLBACK_MODELS"),
        os.getenv("GEMINI_FALLBACK_MODEL"),
        primary_model=primary_model,
    )

    return Settings(
        discord_token=_require_non_empty("DISCORD_TOKEN"),
        gemini_api_key=_require_non_empty("GEMINI_API_KEY"),
        gemini_model=primary_model,
        gemini_fallback_models=fallback_models,
        gemini_thinking_level=_parse_thinking_level(os.getenv("GEMINI_THINKING_LEVEL")),
        gemini_temperature=_parse_temperature(os.getenv("GEMINI_TEMPERATURE")),
        max_history_turns=_parse_positive_int(
            os.getenv("MAX_HISTORY_TURNS"),
            default=10,
            name="MAX_HISTORY_TURNS",
        ),
        discord_channel_name=(
            os.getenv("DISCORD_CHANNEL_NAME", "talk_with_shiraj").strip() or "talk_with_shiraj"
        ),
        discord_channel_id=_parse_optional_int("DISCORD_CHANNEL_ID"),
        discord_guild_id=_parse_optional_int("DISCORD_GUILD_ID"),
        enable_message_content_intent=_parse_bool(
            "ENABLE_MESSAGE_CONTENT_INTENT",
            default=True,
        ),
        enable_user_install=_parse_bool(
            "ENABLE_USER_INSTALL",
            default=False,
        ),
        system_instruction=system_instruction,
        persona_source=persona_source,
    )
