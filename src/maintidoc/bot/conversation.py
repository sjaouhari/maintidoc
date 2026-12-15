"""What the Telegram bot answers (V4, L4.1), without Telegram: each command becomes API calls made
with the linked user's token, and the result becomes plain text (no Markdown: nothing in a
document or a ticket can change the formatting).

The bot keeps one thing per Telegram account: the last ticket draft it showed (request id and
content hash), so that /approve approves exactly the content the technician read. Everything
else is decided by the API: an unlinked account gets no token, a technician only reaches his
family's documents and equipment, a draft is approved only with its exact hash.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Any

import httpx2

from maintidoc.ui.client import ApiClient, ApiError

MAX_MESSAGE_CHARS = 4000  # Telegram refuses messages over 4096 characters
EQUIPMENT_RE = re.compile(r"^EQ-(?:PC|CV)\d{2,3}-\d{2}$")
DEFAULT_PHOTO_QUESTION = (
    "Que signalent les voyants visibles sur cette photo du panneau de commande ?"
)

STATUS = {
    "answered": "Réponse fondée sur les documents",
    "needs_clarification": "Précision nécessaire",
    "insufficient_evidence": "Preuves insuffisantes",
    "refused": "Demande refusée",
}
CLAIM_KINDS = {
    "source": "Fait documenté",
    "visual_observation": "Observation sur la photo",
    "hypothesis": "Hypothèse non confirmée",
}
WELCOME = (
    "Bonjour, je suis MaintiDoc, l'assistant documentaire de maintenance (données fictives).\n"
    "Pour lier votre compte : dans l'interface web, ouvrez « Compte Telegram », obtenez un code "
    "à usage unique, puis envoyez ici /start CODE.\n"
    "Je réponds uniquement à partir des documents autorisés ; je ne pilote aucune machine et ne "
    "remplace ni les procédures de sécurité ni un technicien habilité."
)
HELP = (
    "Commandes :\n"
    "/ask QUESTION — question documentaire (un simple message fonctionne aussi)\n"
    "/analyze — envoyez une photo du panneau, avec votre question en légende\n"
    "/history EQ-PC200-01 — historique des interventions\n"
    "/tickets EQ-PC200-01 — tickets ouverts\n"
    "/create_ticket EQ-PC200-01 CONSTAT — préparer un brouillon de ticket\n"
    "/approve — créer le ticket affiché, tel quel\n"
    "/cancel — abandonner le brouillon affiché"
)
NOT_LINKED = "Compte Telegram non lié. " + WELCOME.split("\n")[1]
UNREACHABLE = "Le service MaintiDoc est injoignable pour le moment : réessayez plus tard."
DATA_NOTICE = "(données du service de maintenance, affichées telles quelles)"


@dataclass(frozen=True)
class PendingDraft:
    request_id: str
    content_hash: str


def split_message(text: str, limit: int = MAX_MESSAGE_CHARS) -> list[str]:
    """Telegram-sized pieces, cut between lines when possible."""
    pieces: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > limit:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(line[:limit])
            line = line[limit:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > limit:
            pieces.append(current)
            candidate = line
        current = candidate
    if current.strip():
        pieces.append(current)
    return pieces or [text[:limit]]


def caption_question(caption: str | None) -> str:
    """The question in a photo caption, without a leading /analyze or /ask command."""
    text = (caption or "").strip()
    match = re.match(r"^/(analyze|ask)(@\w+)?\s*", text, re.IGNORECASE)
    return text[match.end() :].strip() if match else text


def citation_line(ref: dict[str, Any]) -> str:
    return (
        f"- {ref['document_id']} version {ref['document_version']}, page {ref['page']}, "
        f"{ref['element_id']}"
    )


def history_lines(equipment_id: str, interventions: list[dict[str, Any]]) -> list[str]:
    lines = [f"Historique de {equipment_id} {DATA_NOTICE} :"]
    lines += [
        f"- {i['date']} · {i['kind']} · {i['technician']} : {i['summary']}" for i in interventions
    ]
    return lines if interventions else [f"Aucune intervention enregistrée pour {equipment_id}."]


def ticket_lines(tickets: list[dict[str, Any]]) -> list[str]:
    return [
        f"- {t['ticket_id']} ({t['status']}, {t['created_at']}) : {t['title']}" for t in tickets
    ]


class Conversation:
    def __init__(self, api: ApiClient, bot_key: str) -> None:
        self.api, self.bot_key = api, bot_key
        self.pending: dict[str, PendingDraft] = {}  # Telegram account id -> last draft shown
        self._lock = threading.Lock()

    def handle(
        self, command: str, telegram_id: str, args: str = "", photo: bytes | None = None
    ) -> list[str]:
        """The reply to one message, as Telegram-sized texts. Never raises for API errors."""
        try:
            text = self._dispatch(command.lower(), telegram_id, args.strip(), photo)
        except ApiError as error:
            text = str(error)
        except httpx2.HTTPError:
            text = UNREACHABLE
        return split_message(text)

    def _dispatch(self, command: str, telegram_id: str, args: str, photo: bytes | None) -> str:
        if command == "start":
            return self.link(telegram_id, args) if args else WELCOME + "\n\n" + HELP
        if command == "help":
            return HELP
        if command not in {"ask", "analyze", "history", "tickets", "create_ticket", "approve",
                           "cancel"}:  # fmt: skip
            return "Commande inconnue.\n" + HELP
        token = self._token(telegram_id)
        if token is None:
            return NOT_LINKED
        if command == "ask":
            if not args:
                return "Écrivez votre question après /ask, ou simplement en message."
            return self.ask(telegram_id, token, args, None)
        if command == "analyze":
            if photo is None:
                return (
                    "Envoyez une photo du panneau de commande, avec votre question en légende "
                    "(la légende est facultative)."
                )
            return self.ask(telegram_id, token, args or DEFAULT_PHOTO_QUESTION, photo)
        if command in ("history", "tickets"):
            return self.equipment(token, command, args)
        if command == "create_ticket":
            return self.create_ticket(telegram_id, token, args)
        return self.decide(telegram_id, token, approve=command == "approve")

    def _token(self, telegram_id: str) -> str | None:
        try:
            return self.api.bot_token(self.bot_key, telegram_id)
        except ApiError as error:
            if error.status_code == 404:
                return None
            raise

    def link(self, telegram_id: str, code: str) -> str:
        user = self.api.bot_link(self.bot_key, telegram_id, code)["user"]
        return (
            f"Compte lié : {user['display_name']} (groupes : {', '.join(user['groups'])}).\n\n"
            + HELP
        )

    def ask(self, telegram_id: str, token: str, question: str, photo: bytes | None) -> str:
        upload = ("photo.jpg", photo, "image/jpeg") if photo is not None else None
        response = self.api.ask(token, question, upload)
        if response.get("pending_approval"):
            with self._lock:
                self.pending[telegram_id] = PendingDraft(
                    response["request_id"], response["ticket_content_hash"]
                )
        return self.answer_text(response)

    def equipment(self, token: str, command: str, args: str) -> str:
        equipment_id = args.split()[0].upper() if args else ""
        if not EQUIPMENT_RE.match(equipment_id):
            return f"Indiquez le repère de l'équipement, par exemple : /{command} EQ-PC200-01"
        if command == "history":
            data = self.api.history(token, equipment_id)
            header = f"{equipment_id} — {data.get('model')} — {data.get('site')}"
            return "\n".join([header, *history_lines(equipment_id, data["interventions"])])
        tickets = self.api.open_tickets(token, equipment_id)["tickets"]
        if not tickets:
            return f"Aucun ticket ouvert pour {equipment_id}."
        return "\n".join(
            [f"Tickets ouverts de {equipment_id} {DATA_NOTICE} :", *ticket_lines(tickets)]
        )

    def create_ticket(self, telegram_id: str, token: str, args: str) -> str:
        parts = args.split(maxsplit=1)
        equipment_id = parts[0].upper() if parts else ""
        if not EQUIPMENT_RE.match(equipment_id) or len(parts) < 2:
            return (
                "Indiquez le repère puis le constat, par exemple : /create_ticket EQ-PC200-01 "
                "voyant TEMP orange allumé en continu"
            )
        question = f"Prépare un ticket pour {equipment_id} : {parts[1]}"
        return self.ask(telegram_id, token, question, None)

    def decide(self, telegram_id: str, token: str, approve: bool) -> str:
        with self._lock:
            draft = self.pending.get(telegram_id)
        if draft is None:
            return "Aucun brouillon de ticket en attente."
        decision: dict[str, Any] = (
            {"action": "approve", "content_hash": draft.content_hash}
            if approve
            else {"action": "reject"}
        )
        try:
            outcome = self.api.decide(token, draft.request_id, decision)
        except ApiError as error:
            if error.status_code in (404, 409, 410):  # gone, changed or expired: forget it
                self._forget(telegram_id, draft)
            raise
        self._forget(telegram_id, draft)
        lines = [outcome["message"]]
        if outcome.get("ticket_id"):
            lines.append(f"Ticket : {outcome['ticket_id']}")
        return "\n".join(lines)

    def _forget(self, telegram_id: str, draft: PendingDraft) -> None:
        with self._lock:
            if self.pending.get(telegram_id) == draft:
                del self.pending[telegram_id]

    @staticmethod
    def answer_text(response: dict[str, Any]) -> str:
        output = response["output"]
        lines = [f"[{STATUS[output['status']]}]", output["answer"]]
        for claim in output["claims"]:
            lines.append(f"• {CLAIM_KINDS[claim['kind']]} : {claim['text']}")
        if output.get("clarification_question"):
            lines.append(f"Question de précision : {output['clarification_question']}")
        if output.get("proposed_action"):
            lines.append(f"Action proposée : {output['proposed_action']}")
        lines += [f"Incertitude : {u}" for u in output["uncertainties"]]
        if output["citations"]:
            lines += ["", "Sources :", *[citation_line(c) for c in output["citations"]]]
        lines += response.get("notices", [])
        if response.get("history"):
            lines += ["", *history_lines(response["equipment_id"], response["history"])]
        if response.get("open_tickets"):
            lines += ["", "Tickets déjà ouverts :", *ticket_lines(response["open_tickets"])]
        draft = response.get("ticket_draft")
        if draft and response.get("pending_approval"):
            lines += [
                "",
                "Brouillon de ticket, en attente de votre approbation :",
                f"Équipement : {draft['equipment_id']}",
                f"Titre : {draft['title']}",
                f"Description : {draft['description']}",
                f"Empreinte du contenu : {response['ticket_content_hash'][:12]}",
                "Envoyez /approve pour créer ce ticket tel quel, ou /cancel pour l'abandonner "
                "(valable 10 minutes).",
            ]
        return "\n".join(lines)
