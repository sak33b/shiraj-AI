"""Discord client, slash commands, and message routing for shiraj-AI."""

from __future__ import annotations

import logging

import discord
from discord import app_commands, ui
from discord.ext import commands

from shiraj_ai.config import Settings
from shiraj_ai.llm import GeminiResponder
from shiraj_ai.text_utils import chunk_message, parse_dm_prefix, strip_bot_mention

logger = logging.getLogger(__name__)


class StatusLayout(ui.LayoutView):
    """Status view rendered for the `/status` slash command."""

    def __init__(self, settings: Settings, active_turns: int) -> None:
        super().__init__(timeout=180.0)
        channel_target = (
            f"ID `{settings.discord_channel_id}`"
            if settings.discord_channel_id is not None
            else f"`#{settings.discord_channel_name}`"
        )
        fallback = ", ".join(settings.gemini_fallback_models) or "disabled"
        container = ui.Container(
            ui.TextDisplay("# shiraj-AI — Son of Miraj"),
            ui.Separator(visible=True),
            ui.TextDisplay(
                "\n".join(
                    [
                        f"**Model:** `{settings.gemini_model}` (fallbacks: `{fallback}`)",
                        f"**Thinking Level:** `{settings.gemini_thinking_level}`",
                        f"**Temperature:** `{settings.gemini_temperature}`",
                        f"**Persona Source:** `{settings.persona_source}`",
                        f"**Channel Target:** {channel_target}",
                        (
                            f"**Chat Memory:** `{active_turns}` / `{settings.max_history_turns}` "
                            "turns in this chat"
                        ),
                    ]
                )
            ),
            accent_color=discord.Colour.blurple(),
        )
        self.add_item(container)


def resolve_context_key(
    channel: discord.abc.Messageable | discord.InteractionChannel | None,
    user: discord.abc.User,
    *,
    is_private: bool = False,
) -> str:
    """Return the conversation history key for a channel or user DM."""
    if is_private or isinstance(channel, discord.DMChannel):
        return f"dm:{user.id}"
    channel_id = getattr(channel, "id", None)
    if channel_id is not None:
        return f"channel:{channel_id}"
    return f"dm:{user.id}"


def format_user_prompt(message: discord.Message, prompt: str) -> str:
    """Prefix the prompt with the author display name and any replied-to message context."""
    formatted = f"{message.author.display_name}: {prompt}"
    reference = message.reference
    resolved = reference.resolved if reference is not None else None
    if isinstance(resolved, discord.Message):
        quoted = resolved.content.strip()
        if quoted:
            snippet = f"{quoted[:197]}..." if len(quoted) > 200 else quoted
            return f'(replying to {resolved.author.display_name}: "{snippet}")\n{formatted}'
    return formatted


class ShirajBot(commands.Bot):
    """Discord bot handling channel messages, mentions, DMs, and slash commands."""

    def __init__(self, settings: Settings, responder: GeminiResponder) -> None:
        intents = discord.Intents.default()
        intents.message_content = settings.enable_message_content_intent

        enable_user_app = settings.enable_user_install and settings.discord_guild_id is None
        if settings.enable_user_install and settings.discord_guild_id is not None:
            logger.warning(
                "ENABLE_USER_INSTALL is ignored when DISCORD_GUILD_ID is set; "
                "clear DISCORD_GUILD_ID for global User Install commands."
            )

        allowed_installs = (
            app_commands.AppInstallationType(guild=True, user=True)
            if enable_user_app
            else discord.utils.MISSING
        )
        allowed_contexts = (
            app_commands.AppCommandContext(guild=True, dm_channel=True, private_channel=True)
            if enable_user_app
            else discord.utils.MISSING
        )

        super().__init__(
            command_prefix=commands.when_mentioned,
            help_command=None,
            intents=intents,
            allowed_installs=allowed_installs,
            allowed_contexts=allowed_contexts,
        )
        self.settings = settings
        self.responder = responder
        self._register_app_commands()

    def _register_app_commands(self) -> None:
        @self.tree.command(name="ask", description="Talk to Shiraj (son of Miraj).")
        @app_commands.describe(
            prompt="What do you want to say to Shiraj?",
            private="Hide the reply so only you can see it.",
        )
        async def ask_command(
            interaction: discord.Interaction,
            prompt: str,
            private: bool = False,
        ) -> None:
            await interaction.response.defer(thinking=True, ephemeral=private)
            context_key = resolve_context_key(
                interaction.channel,
                interaction.user,
                is_private=private,
            )
            full_prompt = f"{interaction.user.display_name}: {prompt.strip()}"
            reply = await self.responder.generate_reply(context_key, full_prompt)
            for chunk in chunk_message(reply) or ["..."]:
                await interaction.followup.send(chunk, ephemeral=private)

        @self.tree.command(
            name="reset",
            description="Clear conversation history for this chat.",
        )
        async def reset_command(interaction: discord.Interaction) -> None:
            context_key = resolve_context_key(interaction.channel, interaction.user)
            cleared = await self.responder.reset_history(context_key)
            message = (
                "memory wiped—fresh slate, what were we talking about?"
                if cleared
                else "my brain was already empty here!"
            )
            await interaction.response.send_message(message, ephemeral=True)

        @self.tree.command(name="status", description="Show shiraj-AI model, persona, and memory.")
        async def status_command(interaction: discord.Interaction) -> None:
            context_key = resolve_context_key(interaction.channel, interaction.user)
            turns = self.responder.active_turns(context_key)
            view = StatusLayout(self.settings, active_turns=turns)
            await interaction.response.send_message(view=view, ephemeral=True)

        @self.tree.error
        async def on_app_command_error(
            interaction: discord.Interaction,
            error: app_commands.AppCommandError,
        ) -> None:
            logger.exception("App command error in %s", interaction.command, exc_info=error)
            msg = "something went sideways running that command—try again in a sec."
            if interaction.response.is_done():
                await interaction.followup.send(msg, ephemeral=True)
            else:
                await interaction.response.send_message(msg, ephemeral=True)

    async def setup_hook(self) -> None:
        """Sync slash commands once before connecting to the Discord gateway."""
        try:
            if self.settings.discord_guild_id is not None:
                guild = discord.Object(id=self.settings.discord_guild_id)
                self.tree.copy_global_to(guild=guild)
                synced = await self.tree.sync(guild=guild)
                logger.info(
                    "Synced %d slash command(s) to guild %s",
                    len(synced),
                    self.settings.discord_guild_id,
                )
                return

            synced = await self.tree.sync()
            logger.info("Synced %d global slash command(s)", len(synced))
        except discord.HTTPException:
            logger.exception(
                "Failed to sync slash commands. Check bot scopes (applications.commands) "
                "and Developer Portal Installation settings."
            )

    async def on_ready(self) -> None:
        if self.user is not None:
            fallbacks = ", ".join(self.settings.gemini_fallback_models) or "none"
            logger.info(
                "%s (ID: %s) is online! model=%s fallbacks=[%s]",
                self.user,
                self.user.id,
                self.settings.gemini_model,
                fallbacks,
            )

    def _is_configured_channel(self, channel: discord.abc.Messageable) -> bool:
        if self.settings.discord_channel_id is not None:
            if getattr(channel, "id", None) == self.settings.discord_channel_id:
                return True
            return (
                isinstance(channel, discord.Thread)
                and channel.parent_id == self.settings.discord_channel_id
            )

        if getattr(channel, "name", None) == self.settings.discord_channel_name:
            return True
        return (
            isinstance(channel, discord.Thread)
            and getattr(channel.parent, "name", None) == self.settings.discord_channel_name
        )

    def _extract_prompt(self, message: discord.Message) -> tuple[str, bool] | None:
        if isinstance(message.channel, discord.DMChannel):
            prompt, _ = parse_dm_prefix(message.content)
            return (prompt, False) if prompt else None

        if self._is_configured_channel(message.channel):
            prompt, is_private = parse_dm_prefix(message.content)
            if self.user is not None:
                prompt = strip_bot_mention(prompt, self.user.id)
            return (prompt, is_private) if prompt else None

        if (
            self.user is not None
            and self.user.mentioned_in(message)
            and not message.mention_everyone
        ):
            prompt = strip_bot_mention(message.content, self.user.id)
            return (prompt, False) if prompt else None

        return None

    async def _send_reply(
        self,
        message: discord.Message,
        reply: str,
        *,
        is_private: bool,
    ) -> None:
        chunks = chunk_message(reply)
        if not chunks:
            return

        if is_private:
            try:
                for chunk in chunks:
                    await message.author.send(chunk)
            except discord.Forbidden:
                await message.reply(
                    "couldn't slide into your DMs—enable DMs from server members or ask publicly!",
                    mention_author=False,
                )
            return

        if isinstance(message.channel, discord.DMChannel):
            for chunk in chunks:
                await message.channel.send(chunk)
            return

        await message.reply(chunks[0], mention_author=False)
        for chunk in chunks[1:]:
            await message.channel.send(chunk)

    async def _fetch_ambient_context(self, message: discord.Message) -> str:
        """Fetch up to 4 recent messages when mentioned outside the dedicated channel."""
        if (
            isinstance(message.channel, discord.DMChannel)
            or self._is_configured_channel(message.channel)
            or message.reference is not None
        ):
            return ""

        lines: list[str] = []
        try:
            async for prev in message.channel.history(limit=5, before=message):
                text = prev.content.strip()
                if not text:
                    continue
                if self.user is not None:
                    text = strip_bot_mention(text, self.user.id)
                if not text:
                    continue
                snippet = f"{text[:157]}..." if len(text) > 160 else text
                lines.append(f"{prev.author.display_name}: {snippet}")
                if len(lines) >= 4:
                    break
        except (discord.Forbidden, discord.HTTPException):
            return ""

        if not lines:
            return ""
        lines.reverse()
        return "(recent channel context:\n" + "\n".join(lines) + ")\n"

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return

        extracted = self._extract_prompt(message)
        if extracted is None:
            return

        prompt, is_private = extracted
        context_key = resolve_context_key(
            message.channel,
            message.author,
            is_private=is_private,
        )
        formatted_prompt = format_user_prompt(message, prompt)
        ambient = await self._fetch_ambient_context(message)
        if ambient:
            formatted_prompt = f"{ambient}{formatted_prompt}"
        logger.debug(
            "Message from %s (%s, private=%s): %s",
            message.author,
            context_key,
            is_private,
            prompt,
        )

        if is_private:
            reply = await self.responder.generate_reply(context_key, formatted_prompt)
        else:
            async with message.channel.typing():
                reply = await self.responder.generate_reply(context_key, formatted_prompt)

        await self._send_reply(message, reply, is_private=is_private)

    async def close(self) -> None:
        """Close Gemini HTTP resources cleanly alongside Discord gateway shutdown."""
        try:
            await self.responder.aclose()
        finally:
            await super().close()
