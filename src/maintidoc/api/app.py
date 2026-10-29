"""HTTP API (V1): login, question (+ photo), display of cited elements, PDF upload.

The token only proves who is calling: the user (role, groups) is read from the user table at
every request. Access is checked twice (hard rule 2): the search filters by group, and before
anything is shown the API checks each cited element again against the metadata table. A citation
the user may not see blocks the whole response (it would be a bug, never a normal case).
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from PIL import Image

from maintidoc.agent.service import Assistant
from maintidoc.api.quotas import RequestQuota
from maintidoc.api.uploads import UploadRejectedError, check_pdf, upload_entry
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
    EQUIPMENT_MODEL_PATTERN,
    AgentResponse,
    AnswerOutput,
    Chunk,
    User,
    parse_element_id,
)
from maintidoc.storage.metadata import MetadataStore
from maintidoc.vlm.images import ImageRejectedError, load_image

NOT_FOUND = "Élément introuvable ou non autorisé."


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
    # One model-heavy task at a time: the laptop has no memory for two (D-033).
    lock: threading.Lock = field(default_factory=threading.Lock)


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


def create_app(services: Services) -> FastAPI:
    settings, metadata = services.settings, services.stores.metadata
    app = FastAPI(title="MaintiDoc API", version="1.0")
    app.state.services = services

    def log(
        route: str,
        user: User,
        status: int,
        started: float,
        content: dict[str, Any] | None = None,
        **fields: Any,
    ) -> None:
        log_request(
            {
                "route": route,
                "user": hash_user_id(user.user_id, services.user_hash_salt),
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
        user: Annotated[User, Depends(current_user)],
        question: Annotated[str, Form(min_length=1, max_length=2000)],
        photo: Annotated[UploadFile | None, File()] = None,
    ) -> AgentResponse:
        started, request_id = time.perf_counter(), uuid.uuid4().hex
        if not services.quota.allow(user.user_id):
            log("/v1/ask", user, 429, started, request_id=request_id)
            raise HTTPException(429, "Quota de questions atteint : réessayez plus tard.")
        image = read_photo(photo, settings) if photo is not None else None
        with services.lock:
            response, gpu_seconds = services.assistant.ask(question, user, image, request_id)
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

    return app
