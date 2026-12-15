"""HTTP API: login, question (+ photo), display of cited elements, PDF upload (V1); equipment
history, open tickets and the technician's decision on a ticket draft (V3); Telegram account
linking and the bot's short user tokens (V4).

The token only proves who is calling: the user (role, groups) is read from the user table at
every request. Access is checked twice (hard rule 2): the search filters by group, and before
anything is shown the API checks each cited element again against the metadata table. A citation
the user may not see blocks the whole response (it would be a bug, never a normal case).

The bot is a client like the web interface: it holds no rule. With its service key it can only
obtain a token for a Telegram account its user linked with a one-time code; every later call
carries that user's token and goes through the same checks.
"""

from __future__ import annotations

import hmac
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import Response
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from PIL import Image
from pydantic import ValidationError

from maintidoc.agent.budgets import RequestBudget
from maintidoc.agent.mcp_client import MaintenanceTools, McpToolError, McpUnavailableError
from maintidoc.agent.service import Assistant
from maintidoc.agent.tickets import TicketWorkflow, expired, outcome
from maintidoc.api.quotas import GpuQuota, RequestQuota
from maintidoc.api.uploads import UploadRejectedError, check_pdf, upload_entry
from maintidoc.auth.identities import CODE_TTL_S, Identities, account_hash
from maintidoc.auth.tokens import (
    InvalidTokenError,
    create_access_token,
    password_matches,
    read_access_token,
)
from maintidoc.config import Settings
from maintidoc.ingestion.extract import ExtractionSettings
from maintidoc.ingestion.pipeline import Models, Stores, ingest_document
from maintidoc.observability.logs import hash_user_id, log_request
from maintidoc.schemas import (
    DOCUMENT_ID_PATTERN,
    DOCUMENT_VERSION_PATTERN,
    EQUIPMENT_ID_PATTERN,
    EQUIPMENT_MODEL_PATTERN,
    AgentResponse,
    AnswerOutput,
    Chunk,
    Intervention,
    OpenTicket,
    TelegramAccount,
    TelegramLink,
    TicketDecision,
    TicketDraft,
    TicketOutcome,
    User,
    parse_element_id,
)
from maintidoc.security.approval import create_approval_token
from maintidoc.storage.metadata import MetadataStore
from maintidoc.vlm.images import ImageRejectedError, load_image

NOT_FOUND = "Élément introuvable ou non autorisé."
NO_PENDING = "Aucun brouillon de ticket en attente pour cette demande."
REQUEST_ID_RE = re.compile(r"^[0-9a-f]{32}$")
BOT_TOKEN_TTL_S = 300  # one bot message: a short token, fetched again for the next message
LINK_ATTEMPTS_PER_HOUR = 5  # per Telegram account: guessing a code is hopeless


@dataclass
class Services:
    settings: Settings
    users: dict[str, User]
    assistant: Assistant
    stores: Stores
    models: Models  # used to index uploaded PDFs
    extraction: ExtractionSettings
    upload_dir: Path
    jwt_secret: str
    demo_password: str
    user_hash_salt: str
    quota: RequestQuota
    gpu_quota: GpuQuota
    approval_secret: str
    # V4: Telegram account links, and the bot's service key (None: bot endpoints disabled).
    identities: Identities | None = None
    bot_api_key: str | None = None
    link_attempts: RequestQuota = field(
        default_factory=lambda: RequestQuota(LINK_ATTEMPTS_PER_HOUR)
    )
    # One model-heavy task at a time: the laptop has no memory for two (D-033).
    lock: threading.Lock = field(default_factory=threading.Lock)
    # One decision at a time: a draft cannot be approved twice concurrently.
    ticket_lock: threading.Lock = field(default_factory=threading.Lock)


def accessible_element(
    metadata: MetadataStore, user: User, document_id: str, version: str, element_id: str
) -> Chunk | None:
    """The element if it exists and shares a group with the user, else None."""
    chunk = metadata.get_element(document_id, version, element_id)
    if chunk is None or not set(chunk.access_groups) & set(user.groups):
        return None
    return chunk


def display_violations(output: AnswerOutput, user: User, metadata: MetadataStore) -> list[str]:
    """Second access check, on what is about to be shown (claim citations are in `citations`)."""
    return [
        f"{r.document_id}@{r.document_version}#{r.element_id}"
        for r in output.citations
        if accessible_element(metadata, user, r.document_id, r.document_version, r.element_id)
        is None
    ]


def read_photo(photo: UploadFile, settings: Settings) -> Image.Image:
    limit = settings.vlm.max_upload_bytes
    data = photo.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"Image trop volumineuse (maximum {limit // (1024 * 1024)} Mo).")
    try:
        return load_image(data, settings.vlm)
    except ImageRejectedError as error:
        raise HTTPException(400, str(error)) from error


def check_element_path(document_id: str, version: str, element_id: str) -> None:
    try:
        parse_element_id(element_id)
    except ValueError as error:
        raise HTTPException(404, NOT_FOUND) from error
    if not re.fullmatch(DOCUMENT_ID_PATTERN, document_id) or not re.fullmatch(
        DOCUMENT_VERSION_PATTERN, version
    ):
        raise HTTPException(404, NOT_FOUND)


bearer = OAuth2PasswordBearer(tokenUrl="/v1/auth/login", auto_error=False)


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


def current_user(
    services: Annotated[Services, Depends(get_services)],
    token: Annotated[str | None, Depends(bearer)],
) -> User:
    """The caller, read from the user table (the token only carries the user id)."""
    unauthorized = HTTPException(
        401, "Authentification requise ou jeton expiré.", {"WWW-Authenticate": "Bearer"}
    )
    if token is None:
        raise unauthorized
    try:
        user = services.users.get(read_access_token(token, services.jwt_secret))
    except InvalidTokenError as error:
        raise unauthorized from error
    if user is None:
        raise unauthorized
    return user


SessionUser = Annotated[User, Depends(current_user)]
AccessToken = Annotated[str, Depends(bearer)]  # the caller's token, forwarded to the MCP server


def maintenance_tools(services: Services, token: str) -> MaintenanceTools:
    factory = services.assistant.maintenance
    if factory is None:
        raise HTTPException(503, "Service de maintenance non configuré.")
    return factory(token, RequestBudget.from_settings(services.settings.budgets))


def ticket_workflow(services: Services) -> TicketWorkflow:
    if services.assistant.tickets is None:
        raise HTTPException(503, "Service de tickets non configuré.")
    return services.assistant.tickets


def mcp_http_error(error: McpToolError) -> HTTPException:
    if isinstance(error, McpUnavailableError):
        return HTTPException(503, "Service de maintenance injoignable.")
    return HTTPException(404, str(error))


def check_equipment_id(equipment_id: str) -> None:
    if not re.fullmatch(EQUIPMENT_ID_PATTERN, equipment_id):
        raise HTTPException(404, "Équipement introuvable ou non autorisé.")


def identities_of(services: Services) -> Identities:
    if services.identities is None:
        raise HTTPException(503, "Liaison des comptes de messagerie non configurée.")
    return services.identities


def bot_caller(
    services: Annotated[Services, Depends(get_services)],
    x_bot_key: Annotated[str | None, Header()] = None,
) -> Identities:
    """Only the bot service may call the bot endpoints (key compared in constant time)."""
    identities = identities_of(services)
    if services.bot_api_key is None:
        raise HTTPException(503, "Bot non configuré.")
    if x_bot_key is None or not hmac.compare_digest(
        x_bot_key.encode("utf-8"), services.bot_api_key.encode("utf-8")
    ):
        raise HTTPException(401, "Clé du bot invalide.")
    return identities


BotIdentities = Annotated[Identities, Depends(bot_caller)]


def create_app(services: Services) -> FastAPI:
    settings, metadata = services.settings, services.stores.metadata
    app = FastAPI(title="MaintiDoc API", version="1.0")
    app.state.services = services

    def log(
        route: str,
        user: User | None,
        status: int,
        started: float,
        content: dict[str, Any] | None = None,
        **fields: Any,
    ) -> None:
        log_request(
            {
                "route": route,
                "user": hash_user_id(user.user_id, services.user_hash_salt) if user else None,
                "status": status,
                "latency_ms": int((time.perf_counter() - started) * 1000),
                **fields,
            },
            content=content,
            log_content=settings.security.log_content,
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        try:
            version = metadata.get_state("index_version")
        except Exception as error:
            raise HTTPException(503, "Base de métadonnées injoignable.") from error
        return {"status": "ok", "index_version": version or "vide"}

    @app.post("/v1/auth/login")
    def login(form: Annotated[OAuth2PasswordRequestForm, Depends()]) -> dict[str, Any]:
        user = services.users.get(form.username)
        if user is None or not password_matches(form.password, services.demo_password):
            raise HTTPException(401, "Identifiant ou mot de passe incorrect.")
        token = create_access_token(
            user.user_id, services.jwt_secret, settings.security.access_token_ttl_s
        )
        return {"access_token": token, "token_type": "bearer", "user": user.model_dump()}

    @app.get("/v1/me")
    def me(user: Annotated[User, Depends(current_user)]) -> User:
        return user

    @app.post("/v1/ask")
    def ask(
        user: SessionUser,
        token: AccessToken,
        question: Annotated[str, Form(min_length=1, max_length=2000)],
        photo: Annotated[UploadFile | None, File()] = None,
    ) -> AgentResponse:
        started, request_id = time.perf_counter(), uuid.uuid4().hex
        if services.gpu_quota.exhausted(user.user_id):
            log("/v1/ask", user, 429, started, request_id=request_id, quota="gpu")
            raise HTTPException(429, "Quota journalier de calcul GPU atteint : réessayez demain.")
        if not services.quota.allow(user.user_id):
            log("/v1/ask", user, 429, started, request_id=request_id)
            raise HTTPException(429, "Quota de questions atteint : réessayez plus tard.")
        image = read_photo(photo, settings) if photo is not None else None
        with services.lock:
            response, gpu_seconds = services.assistant.ask(
                question, user, image, request_id, access_token=token
            )
        services.gpu_quota.add(user.user_id, gpu_seconds)
        violations = display_violations(response.output, user, metadata)
        if violations:
            log("/v1/ask", user, 500, started, request_id=request_id, acl_violations=violations)
            raise HTTPException(500, "Erreur de contrôle d'accès : la réponse a été bloquée.")
        log(
            "/v1/ask",
            user,
            200,
            started,
            request_id=request_id,
            answer_status=response.output.status,
            citations=len(response.output.citations),
            model_calls=response.meta.model_calls,
            mcp_calls=response.meta.mcp_calls,
            pending_approval=response.pending_approval,
            photo=image is not None,
            gpu_seconds=round(gpu_seconds, 3),
            content={"question": question, "answer": response.output.answer},
        )
        return response

    @app.get("/v1/elements/{document_id}/{version}/{element_id}")
    def element(
        user: Annotated[User, Depends(current_user)],
        document_id: str,
        version: str,
        element_id: str,
    ) -> Any:
        check_element_path(document_id, version, element_id)
        chunk = accessible_element(metadata, user, document_id, version, element_id)
        if chunk is None:
            raise HTTPException(404, NOT_FOUND)
        return {
            "document_id": chunk.ref.document_id,
            "version": chunk.ref.document_version,
            "page": chunk.ref.page,
            "element_id": chunk.ref.element_id,
            "element_type": chunk.element_type,
            "title": chunk.title,
            "text": chunk.text,
            "doc_status": chunk.doc_status,
        }

    @app.get("/v1/elements/{document_id}/{version}/{element_id}/image")
    def element_image(
        user: Annotated[User, Depends(current_user)],
        document_id: str,
        version: str,
        element_id: str,
    ) -> Response:
        """The figure or page image; for a paragraph or a table, the image of its page."""
        check_element_path(document_id, version, element_id)
        chunk = accessible_element(metadata, user, document_id, version, element_id)
        if chunk is not None and chunk.image_key is None:
            chunk = accessible_element(
                metadata, user, document_id, version, f"page_{chunk.ref.page}"
            )
        if chunk is None or chunk.image_key is None:
            raise HTTPException(404, NOT_FOUND)
        return Response(services.stores.objects.get(chunk.image_key), media_type="image/png")

    @app.get("/v1/equipment/{equipment_id}/history")
    def equipment_history(user: SessionUser, token: AccessToken, equipment_id: str) -> Any:
        """Past interventions, read through MCP with the caller's token (hard rule 3)."""
        started = time.perf_counter()
        check_equipment_id(equipment_id)
        try:
            data = maintenance_tools(services, token).history(equipment_id)
        except McpToolError as error:
            log("/v1/equipment/history", user, 404, started)
            raise mcp_http_error(error) from error
        log("/v1/equipment/history", user, 200, started, mcp_calls=1)
        return {
            "equipment_id": equipment_id,
            "model": data.get("model"),
            "site": data.get("site"),
            "interventions": [Intervention.model_validate(i) for i in data["interventions"]],
        }

    @app.get("/v1/equipment/{equipment_id}/tickets")
    def equipment_tickets(user: SessionUser, token: AccessToken, equipment_id: str) -> Any:
        started = time.perf_counter()
        check_equipment_id(equipment_id)
        try:
            data = maintenance_tools(services, token).open_tickets(equipment_id)
        except McpToolError as error:
            log("/v1/equipment/tickets", user, 404, started)
            raise mcp_http_error(error) from error
        log("/v1/equipment/tickets", user, 200, started, mcp_calls=1)
        return {
            "equipment_id": equipment_id,
            "tickets": [OpenTicket.model_validate(t) for t in data["tickets"]],
        }

    @app.get("/v1/tickets/{request_id}")
    def pending_ticket(user: SessionUser, request_id: str) -> TicketOutcome:
        """The draft waiting for this user's decision (another user's draft: 404)."""
        workflow = ticket_workflow(services)
        ticket = (
            workflow.pending(request_id, user.user_id) if REQUEST_ID_RE.match(request_id) else None
        )
        if ticket is None:
            raise HTTPException(404, NO_PENDING)
        return outcome(ticket)

    @app.post("/v1/tickets/{request_id}/decision")
    def ticket_decision(
        user: SessionUser, token: AccessToken, request_id: str, decision: TicketDecision
    ) -> TicketOutcome:
        """Approve, edit or reject the pending draft. Only an approval creates a ticket, with a
        token bound to this user and to the hash of the draft they read (hard rule 4)."""
        started = time.perf_counter()
        workflow = ticket_workflow(services)
        if not REQUEST_ID_RE.match(request_id):
            raise HTTPException(404, NO_PENDING)
        with services.ticket_lock:
            ticket = workflow.pending(request_id, user.user_id)
            if ticket is None:
                raise HTTPException(404, NO_PENDING)
            window = settings.security.approval_token_ttl_s
            if decision.action != "reject" and expired(ticket, window):
                raise HTTPException(
                    410, "Brouillon expiré : reposez la question pour en obtenir un."
                )
            if decision.action == "approve":
                if decision.content_hash != ticket["content_hash"]:
                    raise HTTPException(
                        409, "Le brouillon a changé : relisez-le avant d'approuver."
                    )
                approval = create_approval_token(
                    user.user_id,
                    ticket["content_hash"],
                    request_id,
                    services.approval_secret,
                    window,
                )
                resume: dict[str, Any] = {
                    "action": "approve",
                    "content_hash": ticket["content_hash"],
                    "approval_token": approval,
                }
            elif decision.action == "edit":
                try:
                    draft = TicketDraft(
                        equipment_id=ticket["draft"]["equipment_id"],
                        title=decision.title or "",
                        description=decision.description or "",
                    )
                except ValidationError as error:
                    raise HTTPException(
                        400,
                        "Brouillon invalide : titre sur une ligne (120 caractères au plus), "
                        "description de 2 000 caractères au plus.",
                    ) from error
                resume = {"action": "edit", "draft": draft.model_dump()}
            else:
                resume = {"action": "reject"}
            result = workflow.resume(request_id, token, resume)
        log(
            "/v1/tickets/decision",
            user,
            200,
            started,
            request_id=request_id,
            action=decision.action,
            ticket_status=result.status,
            duplicate=result.duplicate,
        )
        return result

    @app.post("/v1/documents")
    def upload_document(
        user: Annotated[User, Depends(current_user)],
        file: Annotated[UploadFile, File()],
        title: Annotated[str, Form(min_length=3, max_length=120)],
        family: Annotated[Literal["pompes", "compresseurs", "general"], Form()],
        access_groups: Annotated[list[str], Form()],
        version: Annotated[str, Form(pattern=DOCUMENT_VERSION_PATTERN)] = "1.0",
        models: Annotated[str, Form(max_length=200)] = "",
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if user.role != "responsable":
            raise HTTPException(403, "Seul un responsable de maintenance peut charger un document.")
        groups = list(dict.fromkeys(access_groups))
        if not groups or not set(groups) <= set(user.groups):
            raise HTTPException(400, "Choisissez des groupes d'accès parmi les vôtres.")
        model_list = [m.strip().upper() for m in models.split(",") if m.strip()]
        if not all(re.fullmatch(EQUIPMENT_MODEL_PATTERN, m) for m in model_list):
            raise HTTPException(400, "Modèles d'équipement invalides (exemple : PC-200, CV-55).")
        data = file.file.read(settings.api.max_pdf_bytes + 1)
        try:
            pages = check_pdf(data, settings.api)
        except UploadRejectedError as error:
            raise HTTPException(error.status_code, str(error)) from error
        entry = upload_entry(data, pages, title, version, family, model_list, groups)
        if metadata.document_sha(entry["document_id"], version) is not None:
            raise HTTPException(409, "Ce document existe déjà dans cette version.")
        path = services.upload_dir / entry["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        with services.lock:
            elements = ingest_document(
                entry, services.upload_dir, services.extraction, services.models, services.stores
            )
        log("/v1/documents", user, 200, started, pages=pages, elements=elements)
        return {
            "document_id": entry["document_id"],
            "version": version,
            "pages": pages,
            "elements": elements,
        }

    # --- V4: Telegram accounts (L4.2) -------------------------------------------------------

    @app.post("/v1/link-codes")
    def link_code(user: SessionUser) -> dict[str, Any]:
        """A one-time code (10 min) that links a Telegram account to the logged-in user."""
        started = time.perf_counter()
        code = identities_of(services).create_code(user.user_id)
        log("/v1/link-codes", user, 200, started)
        return {"code": code, "expires_in_s": CODE_TTL_S}

    @app.delete("/v1/links/telegram")
    def unlink_telegram(user: SessionUser) -> dict[str, int]:
        started = time.perf_counter()
        removed = identities_of(services).unlink("telegram", user.user_id)
        log("/v1/links/telegram", user, 200, started, removed=removed)
        return {"removed": removed}

    @app.post("/v1/bot/link")
    def bot_link(identities: BotIdentities, body: TelegramLink) -> dict[str, Any]:
        started = time.perf_counter()
        account = account_hash("telegram", body.telegram_id, services.user_hash_salt)
        if not services.link_attempts.allow(account):
            log("/v1/bot/link", None, 429, started)
            raise HTTPException(429, "Trop de tentatives de liaison : réessayez dans une heure.")
        user_id = identities.redeem("telegram", body.telegram_id, body.code)
        user = services.users.get(user_id) if user_id else None
        if user is None:
            log("/v1/bot/link", None, 400, started)
            raise HTTPException(400, "Code invalide, déjà utilisé ou expiré.")
        log("/v1/bot/link", user, 200, started)
        return {"user": user.model_dump()}

    @app.post("/v1/bot/token")
    def bot_token(identities: BotIdentities, body: TelegramAccount) -> dict[str, Any]:
        """A short token of the user linked to this Telegram account; nothing for the others."""
        user_id = identities.user_of("telegram", body.telegram_id)
        user = services.users.get(user_id) if user_id else None
        if user is None:
            raise HTTPException(404, "Compte Telegram non lié à un utilisateur MaintiDoc.")
        token = create_access_token(user.user_id, services.jwt_secret, BOT_TOKEN_TTL_S)
        return {"access_token": token, "token_type": "bearer", "user": user.model_dump()}

    return app
