"""Application entrypoint for shiraj-AI."""

from __future__ import annotations

import logging
import sys

import discord

from shiraj_ai.bot import ShirajBot
from shiraj_ai.config import load_settings
from shiraj_ai.llm import GeminiResponder


def main() -> None:
    """Configure logging, validate settings, and run ShirajBot."""
    discord.utils.setup_logging(level=logging.INFO, root=True)
    logger = logging.getLogger(__name__)

    try:
        settings = load_settings()
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    responder = GeminiResponder(settings)
    bot = ShirajBot(settings=settings, responder=responder)
    bot.run(settings.discord_token, log_handler=None)


__all__ = ["GeminiResponder", "ShirajBot", "load_settings", "main"]
