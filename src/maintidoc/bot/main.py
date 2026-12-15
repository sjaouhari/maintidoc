"""Telegram bot (aiogram 3, long polling): a thin layer over `Conversation` (V4, L4.1).

Run: `python -m maintidoc.bot.main` (service `bot` of Docker Compose, `make bot`). Needs
TELEGRAM_BOT_TOKEN (BotFather) and BOT_API_KEY in the environment, and the API at API_URL.
Private chats only: an answer may quote documents restricted to the user's groups.
"""

from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher, F, Router
from aiogram.enums import ChatType
from aiogram.filters import Command, CommandObject
from aiogram.types import BotCommand, Message

from maintidoc.bot.conversation import Conversation, caption_question
from maintidoc.config import get_secret, get_settings
from maintidoc.ui.client import ApiClient

COMMANDS = {
    "start": "Lier votre compte : /start CODE",
    "ask": "Question documentaire",
    "analyze": "Analyser une photo du panneau",
    "history": "Historique d'un équipement",
    "tickets": "Tickets ouverts d'un équipement",
    "create_ticket": "Préparer un brouillon de ticket",
    "approve": "Approuver le brouillon affiché",
    "cancel": "Abandonner le brouillon affiché",
    "help": "Aide",
}


def build_router(conversation: Conversation) -> Router:
    router = Router()
    router.message.filter(F.chat.type == ChatType.PRIVATE)

    async def reply(message: Message, command: str, args: str, photo: bytes | None = None) -> None:
        if message.from_user is None:
            return
        # The API call is blocking and may take tens of seconds on a CPU: off the event loop.
        texts = await asyncio.to_thread(
            conversation.handle, command, str(message.from_user.id), args, photo
        )
        for text in texts:
            await message.answer(text)

    # Registered first: a photo whose caption starts with /analyze is a photo, not a command.
    @router.message(F.photo)
    async def on_photo(message: Message, bot: Bot) -> None:
        if not message.photo:
            return
        buffer = await bot.download(message.photo[-1])  # the largest size Telegram kept (JPEG)
        photo = buffer.read() if buffer is not None else None
        await reply(message, "analyze", caption_question(message.caption), photo)

    @router.message(Command(*COMMANDS))
    async def on_command(message: Message, command: CommandObject) -> None:
        await reply(message, command.command, command.args or "")

    @router.message(F.text)
    async def on_text(message: Message) -> None:
        text = message.text or ""
        await reply(message, "help" if text.startswith("/") else "ask", text)

    return router


async def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = get_settings()
    conversation = Conversation(
        ApiClient.connect(settings.api.base_url), get_secret("BOT_API_KEY").get_secret_value()
    )
    bot = Bot(get_secret("TELEGRAM_BOT_TOKEN").get_secret_value())
    await bot.set_my_commands([BotCommand(command=c, description=d) for c, d in COMMANDS.items()])
    dispatcher = Dispatcher()
    dispatcher.include_router(build_router(conversation))
    await dispatcher.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(run())
