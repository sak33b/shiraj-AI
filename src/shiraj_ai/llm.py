"""Asynchronous Google GenAI client and conversation history management."""

from __future__ import annotations

import asyncio
import logging
import re
from collections import Counter, defaultdict, deque

from google import genai
from google.genai import errors, types

from shiraj_ai.config import Settings

logger = logging.getLogger(__name__)

_TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_FALLBACK_STATUS_CODES = _TRANSIENT_STATUS_CODES | {404}
_TOKEN_RE = re.compile(r"[a-zA-Z]{3,}")
_COMMON_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "you",
        "are",
        "not",
        "but",
        "that",
        "this",
        "what",
        "just",
        "like",
        "have",
        "with",
        "your",
        "its",
        "can",
        "will",
        "was",
        "too",
        "out",
        "all",
        "now",
        "why",
        "how",
    }
)


def _compose_system_instruction(persona: str) -> str:
    return (
        "PRIORITY RULES (follow in exact order):\n"
        "1. Relevance in voice: Always understand and directly respond to what the user just "
        "asked or said using the persona's authentic Banglish/casual voice—never switch into "
        "generic ChatGPT or Western/American idioms.\n"
        "2. No parroting or loops: Never force catchphrases, emojis, or slang into every reply, "
        "and never repeat words or sentence patterns from your recent messages.\n"
        "3. Improvise naturally: Use the persona guide below for tone, vocabulary, and rhythm—"
        "never copy its example lines verbatim.\n\n"
        "--- PERSONA GUIDE ---\n"
        f"{persona}"
    )


def _extract_repeated_words(history: deque[types.Content]) -> list[str]:
    model_texts = [
        part.text
        for item in history
        if item.role == "model"
        for part in (item.parts or ())
        if getattr(part, "text", None)
    ]
    recent = model_texts[-3:]
    if not recent:
        return []

    turn_presence: Counter[str] = Counter()
    latest_counts: Counter[str] = Counter()
    for idx, text in enumerate(recent):
        tokens = [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _COMMON_WORDS]
        turn_presence.update(set(tokens))
        if idx == len(recent) - 1:
            latest_counts.update(tokens)

    repeated = [
        word
        for word, count in turn_presence.most_common()
        if count >= 2 or latest_counts[word] >= 2
    ]
    return repeated[:6]


def _build_turn_prompt(prompt: str, history: deque[types.Content]) -> str:
    repeated = _extract_repeated_words(history)
    if not repeated:
        return prompt
    avoid = ", ".join(repeated)
    return (
        f"{prompt}\n\n"
        "[Style note: respond directly to the message above and avoid reusing recent words: "
        f"{avoid}]"
    )


def _build_config(
    settings: Settings,
    *,
    model: str,
    system_instruction: str,
) -> types.GenerateContentConfig:
    level = settings.gemini_thinking_level.upper()
    if level == "MINIMAL" and "flash-lite" not in model:
        level = "LOW"
    return types.GenerateContentConfig(
        system_instruction=system_instruction,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel(level)),
        temperature=settings.gemini_temperature,
    )


class GeminiResponder:
    """Async Gemini responder with bounded per-context conversation history."""

    def __init__(
        self,
        settings: Settings,
        client: genai.Client | None = None,
        *,
        retry_delay_seconds: float = 1.0,
    ) -> None:
        self._settings = settings
        self._client = client or genai.Client(api_key=settings.gemini_api_key)
        self._retry_delay = retry_delay_seconds
        self._max_messages = settings.max_history_turns * 2
        self._histories: dict[str, deque[types.Content]] = {}
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        composed_instruction = _compose_system_instruction(settings.system_instruction)
        self._model_chain: tuple[tuple[str, types.GenerateContentConfig], ...] = tuple(
            (
                model,
                _build_config(
                    settings,
                    model=model,
                    system_instruction=composed_instruction,
                ),
            )
            for model in (settings.gemini_model, *settings.gemini_fallback_models)
        )

    def active_turns(self, context_key: str) -> int:
        """Return the number of stored user+model turns for a conversation context."""
        history = self._histories.get(context_key)
        return (len(history) // 2) if history else 0

    async def reset_history(self, context_key: str) -> bool:
        """Clear stored history for `context_key`. Returns True if any turns existed."""
        async with self._locks[context_key]:
            return self._histories.pop(context_key, None) is not None

    async def _generate_with_chain(
        self,
        *,
        contents: list[types.Content],
        context_key: str,
    ) -> types.GenerateContentResponse | str:
        last_api_error: errors.APIError | None = None
        for idx, (model, config) in enumerate(self._model_chain):
            if idx > 0 and self._retry_delay > 0:
                await asyncio.sleep(self._retry_delay)
            try:
                response = await self._client.aio.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            except errors.APIError as exc:
                last_api_error = exc
                if exc.code in _FALLBACK_STATUS_CODES and idx + 1 < len(self._model_chain):
                    next_model = self._model_chain[idx + 1][0]
                    logger.warning(
                        "Model %s returned %s; falling back to %s for context=%s",
                        model,
                        exc.code,
                        next_model,
                        context_key,
                    )
                    continue
                return self._friendly_api_error_reply(exc, context_key)
            except Exception:
                logger.exception(
                    "Unexpected error calling %s for context=%s",
                    model,
                    context_key,
                )
                return "oof, something broke on my end just now. hit me up again in a sec."

            if idx > 0:
                logger.info("Fallback model %s succeeded for context=%s", model, context_key)
            return response

        assert last_api_error is not None
        return self._friendly_api_error_reply(last_api_error, context_key)

    def _friendly_api_error_reply(self, exc: errors.APIError, context_key: str) -> str:
        if exc.code == 429:
            logger.warning("Gemini rate limit hit (429) for context=%s", context_key)
            return (
                "yo chill for a second, Google's free tier told me to catch my breath "
                "(rate limit hit). try again in a moment!"
            )
        if exc.code in _TRANSIENT_STATUS_CODES:
            logger.warning(
                "Gemini temporarily unavailable (code=%s) for context=%s",
                exc.code,
                context_key,
            )
            return (
                "yo Google's servers are getting slammed right now (high demand), "
                "hit me up again in a few seconds!"
            )
        logger.exception("Gemini APIError (code=%s) for context=%s", exc.code, context_key)
        return "oof, my brain glitched talking to Gemini right now. try again in a bit."

    async def generate_reply(self, context_key: str, prompt: str) -> str:
        """Send `prompt` with rolling conversation history and return Shiraj's reply."""
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            return "say something first bro, you just pinged me into the void."

        async with self._locks[context_key]:
            history_deque = self._histories.get(context_key)
            if history_deque is None:
                history_deque = deque(maxlen=self._max_messages)
                self._histories[context_key] = history_deque

            api_prompt = _build_turn_prompt(cleaned_prompt, history_deque)
            api_user_turn = types.Content(
                role="user",
                parts=[types.Part.from_text(text=api_prompt)],
            )
            result = await self._generate_with_chain(
                contents=[*history_deque, api_user_turn],
                context_key=context_key,
            )
            if isinstance(result, str):
                return result

            reply_text = (result.text or "").strip()
            if not reply_text:
                logger.warning("Empty Gemini response for context=%s", context_key)
                return "hmm, drew a complete blank on that one—say it differently?"

            stored_user_turn = types.Content(
                role="user",
                parts=[types.Part.from_text(text=cleaned_prompt)],
            )
            model_turn = types.Content(
                role="model",
                parts=[types.Part.from_text(text=reply_text)],
            )
            history_deque.append(stored_user_turn)
            history_deque.append(model_turn)
            return reply_text

    async def aclose(self) -> None:
        """Close the underlying async HTTP transport cleanly."""
        await self._client.aio.aclose()
