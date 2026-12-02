<h1 align="center">
  <span>shiraj-AI</span>
  <img width="auto" height="50px" src="asset/p.png" />
</h1>

<p align="center"><i>
A Discord friend-mimicry bot starring <strong>Shiraj</strong> (son of Miraj), powered by Google Gemini and <code>discord.py</code> 2.7+.
</i></p>

## Features

- **Async Google GenAI (`google-genai`)**: Uses `gemini-3.5-flash-lite` (with automatic fallback across `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.1-flash-lite`, and `gemini-3-flash-preview` via `GEMINI_FALLBACK_MODELS`) asynchronously via `client.aio.models.generate_content` with `ThinkingConfig(thinking_level=...)` and graceful `429`/`503` handling.
- **Custom Friend Persona + Memory**: Loads your custom `persona.md` (gitignored so personal inside jokes stay private; falls back to `persona.example.md`) and keeps rolling multi-turn context per channel or DM.
- **Hybrid Discord UX (`discord.py >= 2.7.1`)**:
  - Chat naturally in your configured channel (`#talk_with_shiraj` by default), start a message with `?` for a private DM reply, `@mention` the bot in any channel, or DM it directly.
  - Slash commands (`/ask`, `/reset`, `/status`), with optional personal **User-Installable App** support when `ENABLE_USER_INSTALL=true` (for public bots).
  - `/status` rendered with **Discord Components V2** (`discord.ui.LayoutView`).
- **Safe & Resilient**: Chunked replies (`<= 2000` characters), typing indicators, structured logging, safe handling of empty/attachment-only messages, and `.env` credential management managed by `uv`.

---

## Setup

### 1. Prerequisites
- [uv](https://docs.astral.sh/uv/) (`>= 0.13`)
- Python `3.12+` (managed automatically by `uv`)
- A [Google AI Studio](https://aistudio.google.com/) API key for Gemini (`gemini-3.5-flash-lite` and Gemini 3.x fallbacks)
- A [Discord Developer Portal](https://discord.com/developers/applications) application & bot token

### 2. Install Dependencies
```powershell
uv sync --all-groups
```

### 3. Configure `.env` & `persona.md`
1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Fill in `DISCORD_TOKEN` and `GEMINI_API_KEY` inside `.env`.
   - Optionally set `DISCORD_GUILD_ID` during development so slash commands sync instantaneously to your test server instead of waiting for global propagation.
   - Optionally set `DISCORD_CHANNEL_ID` (takes precedence over `DISCORD_CHANNEL_NAME=talk_with_shiraj`).
   - Adjust `GEMINI_THINKING_LEVEL` (`minimal`, `low`, `medium`, `high` — `minimal` automatically upgrades to `low` on non-lite fallback models).
3. Customize `persona.md` (already gitignored—copy from `persona.example.md` if missing) with Shiraj's jokes, slang, and lore.

### 4. Discord Developer Portal Settings
1. Under **Bot**:
   - Enable **Message Content Intent** under *Privileged Gateway Intents* (required for unmentioned messages in `#talk_with_shiraj`; `/ask`, `@mentions`, and DMs work even if `ENABLE_MESSAGE_CONTENT_INTENT=false`).
2. Under **Installation** (for private vs. public apps):
   - For a **private bot** (**Public Bot** OFF): set **Install Link** to **None**, leave only **Guild Install** enabled, keep `ENABLE_USER_INSTALL=false` in `.env`, and invite via **OAuth2 → URL Generator** (`Guild Install`, scopes `bot` + `applications.commands`).
   - For a **public bot** with personal DMs across servers: turn **Public Bot** ON, enable **User Install** alongside **Guild Install**, and set `ENABLE_USER_INSTALL=true` in `.env` (with `DISCORD_GUILD_ID` blank).
3. Ensure the bot has channel permissions: **View Channels**, **Send Messages**, **Send Messages in Threads**, and **Read Message History**.

---

## Running the Bot

```powershell
uv run shiraj-ai
```

Or run as a Python module:

```powershell
uv run python -m shiraj_ai
```

### Ways to Talk to Shiraj
- **Dedicated channel (`#talk_with_shiraj`)**: Send any message; prefix with `?` (e.g., `?secret question`) to get the reply in your DMs.
- **Anywhere in a server**: `@shiraj-AI <message>` or reply directly to one of Shiraj's messages.
- **Direct Messages**: Message the bot directly.
- **Slash Commands**:
  - `/ask prompt [private]` — Ask Shiraj anything (optionally ephemeral).
  - `/reset` — Clear Shiraj's rolling short-term memory for the current channel or DM.
  - `/status` — View active model, thinking level, persona source, and memory turns.

---

## Development

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```
