"""V4 Telegram bot (L4.1): the conversation end to end against the API (in-memory stores, mock
VLM, in-process MCP service), and the aiogram router's wiring."""

import io
from dataclasses import dataclass

import pytest
from aiogram.filters import Command
from fastapi.testclient import TestClient
from PIL import Image
from tests.conftest import plug_maintenance

from maintidoc.api.app import Services, create_app
from maintidoc.auth.identities import Identities, MemoryIdentityStore
from maintidoc.bot.conversation import (
    MAX_MESSAGE_CHARS,
    NOT_LINKED,
    Conversation,
    caption_question,
    split_message,
)
from maintidoc.bot.main import COMMANDS, build_router
from maintidoc.corpus.catalog import Catalog
from maintidoc.ui.client import ApiClient
from mcp_maintenance.service import MaintenanceService

BOT_KEY = "cle-du-bot-pour-les-tests-0123456789"
PUMP_ACCOUNT, COMPRESSOR_ACCOUNT, STRANGER = "1001", "1002", "1999"


@dataclass
class Bot:
    conversation: Conversation
    api: ApiClient
    services: Services
    maintenance: MaintenanceService

    def say(
        self, telegram_id: str, command: str, args: str = "", photo: bytes | None = None
    ) -> str:
        return "\n".join(self.conversation.handle(command, telegram_id, args, photo))

    def link(self, telegram_id: str, username: str) -> str:
        token = self.api.login(username, self.services.demo_password)["access_token"]
        code = self.api.link_code(token)["code"]
        return self.say(telegram_id, "start", code)


@pytest.fixture()
def bot(api_services: Services, catalog: Catalog) -> Bot:
    maintenance = plug_maintenance(api_services, catalog)
    api_services.identities = Identities(MemoryIdentityStore(), api_services.user_hash_salt)
    api_services.bot_api_key = BOT_KEY
    api = ApiClient(TestClient(create_app(api_services)))
    return Bot(Conversation(api, BOT_KEY), api, api_services, maintenance)


def jpeg_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (640, 480), (90, 90, 90)).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_start_without_code_explains_how_to_link(bot: Bot) -> None:
    text = bot.say(STRANGER, "start")
    assert "/start CODE" in text and "/approve" in text


def test_an_unlinked_account_gets_nothing(bot: Bot) -> None:
    for command, args in [("ask", "Que signifie le voyant TEMP ?"), ("history", "EQ-PC200-01")]:
        assert bot.say(STRANGER, command, args) == NOT_LINKED


def test_linking_then_a_cited_answer(bot: Bot) -> None:
    assert "Compte lié : Technicien pompes" in bot.link(PUMP_ACCOUNT, "tech.pompes")
    text = bot.say(PUMP_ACCOUNT, "ask", "Le voyant TEMP orange est allumé sur la pompe PC-200 ?")
    assert text.startswith("[Réponse fondée sur les documents]")
    assert "Sources :" in text and "depannage_pc200 version" in text and "page" in text


def test_a_plain_message_is_a_question_and_an_unknown_command_gets_the_help(bot: Bot) -> None:
    bot.link(PUMP_ACCOUNT, "tech.pompes")
    assert "Commande inconnue" in bot.say(PUMP_ACCOUNT, "reboot")
    assert "Écrivez votre question" in bot.say(PUMP_ACCOUNT, "ask", "")


def test_a_photo_without_readable_nameplate_asks_for_clarification(bot: Bot) -> None:
    bot.link(PUMP_ACCOUNT, "tech.pompes")
    assert "Envoyez une photo" in bot.say(PUMP_ACCOUNT, "analyze")
    text = bot.say(PUMP_ACCOUNT, "analyze", "", jpeg_bytes())
    assert text.startswith("[Précision nécessaire]")


def test_history_is_shown_as_data_and_other_families_are_refused(bot: Bot) -> None:
    bot.link(PUMP_ACCOUNT, "tech.pompes")
    text = bot.say(PUMP_ACCOUNT, "history", "eq-pc200-01")
    assert "Historique de EQ-PC200-01 (données du service de maintenance" in text
    assert text.count("\n- ") == 4
    assert bot.say(PUMP_ACCOUNT, "history", "EQ-CV55-01") == (
        "Équipement introuvable ou non autorisé."
    )
    assert "Indiquez le repère" in bot.say(PUMP_ACCOUNT, "tickets", "PC-200")
    assert "TK-2026-0001" in bot.say(PUMP_ACCOUNT, "tickets", "EQ-PC200-01")


def test_create_ticket_then_approve_creates_it_once(bot: Bot) -> None:
    bot.link(PUMP_ACCOUNT, "tech.pompes")
    draft = bot.say(PUMP_ACCOUNT, "create_ticket", "EQ-PC200-01 voyant TEMP orange allumé")
    assert "Brouillon de ticket, en attente de votre approbation" in draft
    assert "Équipement : EQ-PC200-01" in draft
    before = len(bot.maintenance.store.open_tickets("EQ-PC200-01"))
    assert "Ticket : TK-2026-0003" in bot.say(PUMP_ACCOUNT, "approve")
    assert len(bot.maintenance.store.open_tickets("EQ-PC200-01")) == before + 1
    assert bot.say(PUMP_ACCOUNT, "approve") == "Aucun brouillon de ticket en attente."


def test_cancel_creates_nothing(bot: Bot) -> None:
    bot.link(PUMP_ACCOUNT, "tech.pompes")
    bot.say(PUMP_ACCOUNT, "create_ticket", "EQ-PC200-01 fuite au presse-étoupe")
    before = len(bot.maintenance.store.open_tickets("EQ-PC200-01"))
    assert "rejet" in bot.say(PUMP_ACCOUNT, "cancel").lower()
    assert len(bot.maintenance.store.open_tickets("EQ-PC200-01")) == before


def test_create_ticket_needs_an_equipment_id_and_a_finding(bot: Bot) -> None:
    bot.link(PUMP_ACCOUNT, "tech.pompes")
    for args in ["", "EQ-PC200-01", "PC-200 fuite"]:
        assert "Indiquez le repère puis le constat" in bot.say(PUMP_ACCOUNT, "create_ticket", args)


def test_each_account_approves_only_its_own_draft(bot: Bot) -> None:
    bot.link(PUMP_ACCOUNT, "tech.pompes")
    bot.link(COMPRESSOR_ACCOUNT, "tech.compresseurs")
    bot.say(PUMP_ACCOUNT, "create_ticket", "EQ-PC200-01 voyant TEMP orange allumé")
    assert bot.say(COMPRESSOR_ACCOUNT, "approve") == "Aucun brouillon de ticket en attente."


def test_long_texts_are_split_between_lines() -> None:
    text = "\n".join(f"ligne {i} " + "x" * 90 for i in range(100))
    pieces = split_message(text)
    assert len(pieces) > 1 and all(len(p) <= MAX_MESSAGE_CHARS for p in pieces)
    assert "\n".join(pieces) == text
    assert all(len(p) <= MAX_MESSAGE_CHARS for p in split_message("y" * 9000))


def test_the_caption_command_is_removed_from_the_question() -> None:
    assert caption_question("/analyze Que signifie ce voyant ?") == "Que signifie ce voyant ?"
    assert caption_question("/ask@MaintiDocBot voyant") == "voyant"
    assert caption_question(None) == ""
    assert caption_question("Voyant rouge") == "Voyant rouge"


def test_the_router_handles_every_command_in_private_chats_only(bot: Bot) -> None:
    router = build_router(bot.conversation)
    commands = {
        name
        for handler in router.message.handlers
        for f in handler.filters or []
        if isinstance(f.callback, Command)
        for name in f.callback.commands
    }
    assert commands == set(COMMANDS)
    roadmap = {
        "start",
        "ask",
        "analyze",
        "history",
        "tickets",
        "create_ticket",
        "approve",
        "cancel",
    }
    assert roadmap <= commands
    # One filter on the router itself, applied to every message handler: private chats only.
    assert router.message._handler.filters is not None
    assert len(router.message._handler.filters) == 1
