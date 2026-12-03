"""The maintenance service behind the MCP tools: every call is authorized here (hard rule 3).

The caller is identified by the user's access token (JWT) sent in the HTTP headers, never by an
argument. The equipment's family decides the group needed: a pump technician cannot read the
history of a compressor. An unknown and a forbidden equipment get the same answer, so the
answer does not reveal which equipment exists.

`create_ticket` also checks the approval token (hard rule 4): bound to this user and to the
exact title and description, not expired, and single-use (its nonce is the idempotency key).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from maintidoc.auth.tokens import InvalidTokenError, read_access_token
from maintidoc.schemas import TicketDraft, User
from maintidoc.security.approval import InvalidApprovalError, verify_approval_token
from mcp_maintenance.store import DuplicateTicketError, MaintenanceStore

logger = logging.getLogger("maintidoc.mcp")
NOT_FOUND = "Équipement introuvable ou non autorisé."


class ToolDeniedError(Exception):
    """The call is refused: missing or invalid identity, group, or approval."""


@dataclass
class MaintenanceService:
    store: MaintenanceStore
    users: dict[str, User]
    jwt_secret: str
    approval_secret: str
    user_hash_salt: str
    now: Callable[[], dt.datetime] = field(default=lambda: dt.datetime.now(dt.UTC))

    def caller(self, bearer: str | None) -> User:
        if not bearer:
            raise ToolDeniedError("Authentification requise.")
        try:
            user = self.users.get(read_access_token(bearer, self.jwt_secret))
        except InvalidTokenError as error:
            raise ToolDeniedError("Jeton d'accès invalide ou expiré.") from error
        if user is None:
            raise ToolDeniedError("Utilisateur inconnu.")
        return user

    def _equipment(self, user: User, equipment_id: str) -> dict[str, Any]:
        equipment = self.store.equipment(equipment_id)
        if equipment is None or equipment["access_group"] not in user.groups:
            raise ToolDeniedError(NOT_FOUND)
        return equipment

    def _log(self, tool: str, user: User | None, status: str, **fields: Any) -> None:
        who = (
            hmac.new(
                self.user_hash_salt.encode(), user.user_id.encode(), hashlib.sha256
            ).hexdigest()[:16]
            if user
            else None
        )
        logger.info("mcp_tool=%s user=%s status=%s %s", tool, who, status, fields or "")

    def _run(self, tool: str, bearer: str | None, action: Callable[[User], dict[str, Any]]) -> Any:
        user = None
        try:
            user = self.caller(bearer)
            result = action(user)
        except ToolDeniedError:
            self._log(tool, user, "refusé")
            raise
        self._log(tool, user, "ok")
        return result

    def get_equipment_history(self, bearer: str | None, equipment_id: str) -> dict[str, Any]:
        def action(user: User) -> dict[str, Any]:
            equipment = self._equipment(user, equipment_id)
            return {
                "equipment_id": equipment_id,
                "model": equipment["model"],
                "site": equipment["site"],
                "interventions": self.store.interventions(equipment_id),
            }

        return dict(self._run("get_equipment_history", bearer, action))

    def get_open_tickets(self, bearer: str | None, equipment_id: str) -> dict[str, Any]:
        def action(user: User) -> dict[str, Any]:
            self._equipment(user, equipment_id)
            return {"equipment_id": equipment_id, "tickets": self.store.open_tickets(equipment_id)}

        return dict(self._run("get_open_tickets", bearer, action))

    def create_ticket(
        self,
        bearer: str | None,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
    ) -> dict[str, Any]:
        def action(user: User) -> dict[str, Any]:
            self._equipment(user, equipment_id)
            try:
                draft = TicketDraft(equipment_id=equipment_id, title=title, description=description)
            except ValueError as error:
                raise ToolDeniedError("Contenu du ticket invalide.") from error
            now = self.now()
            try:
                approval = verify_approval_token(
                    approval_token,
                    self.approval_secret,
                    user.user_id,
                    draft.content_hash(),
                    now=now.timestamp(),
                )
            except InvalidApprovalError as error:
                raise ToolDeniedError(f"Création refusée : {error}.") from error
            try:
                ticket_id = self.store.create_ticket(
                    draft.equipment_id,
                    draft.title,
                    draft.description,
                    user.user_id,
                    now.isoformat(timespec="seconds"),
                    draft.content_hash(),
                    approval.nonce,
                )
            except DuplicateTicketError as duplicate:
                return {"ticket_id": duplicate.ticket_id, "duplicate": True}
            return {"ticket_id": ticket_id, "duplicate": False}

        return dict(self._run("create_ticket", bearer, action))
