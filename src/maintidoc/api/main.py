"""Production wiring of the API: real stores, embedders, reranker and the configured VLM.

Started with `uvicorn --factory maintidoc.api.main:create_production_app` (see `make api`).
Secrets are read from the environment here, once, at start-up (hard rule 7).
"""

from __future__ import annotations

import logging

from fastapi import FastAPI

from maintidoc.agent.budgets import RequestBudget
from maintidoc.agent.checkpoints import postgres_checkpointer, purge_old_threads
from maintidoc.agent.mcp_client import MaintenanceTools, McpMaintenance
from maintidoc.agent.prompts import PromptRegistry
from maintidoc.agent.service import Assistant, MaintenanceFactory
from maintidoc.agent.tickets import TicketWorkflow
from maintidoc.api.app import Services, create_app
from maintidoc.api.quotas import GpuQuota, RequestQuota
from maintidoc.auth.identities import Identities, PostgresIdentityStore
from maintidoc.auth.users import DEMO_USERS
from maintidoc.config import REPO_ROOT, MissingSecretError, Settings, get_secret, get_settings
from maintidoc.ingestion.embedders import IMAGE_DIM, TEXT_DIM, llama_embed_models, make_embedders
from maintidoc.ingestion.extract import ExtractionSettings
from maintidoc.ingestion.ocr import make_ocr
from maintidoc.ingestion.pipeline import Models, Stores
from maintidoc.ingestion.run import make_describer
from maintidoc.retrieval.rerank import make_reranker
from maintidoc.retrieval.retriever import Retriever
from maintidoc.security.egress import allowed_hosts
from maintidoc.storage.metadata import PostgresMetadataStore, postgres_conninfo, postgres_params
from maintidoc.storage.objects import make_object_store
from maintidoc.storage.vectors import VectorIndex
from maintidoc.vlm.factory import make_backend

UPLOAD_DIR = REPO_ROOT / "data" / "uploads"
logger = logging.getLogger("maintidoc.api")


def maintenance_factory(settings: Settings) -> MaintenanceFactory:
    """One MCP client per request, with the caller's token; the MCP host must be allowlisted."""
    allowed = allowed_hosts(settings)

    def make(access_token: str, budget: RequestBudget) -> MaintenanceTools:
        return McpMaintenance(settings.services.mcp_url, access_token, allowed, budget)

    return make


def ticket_workflow(settings: Settings, maintenance: MaintenanceFactory) -> TicketWorkflow:
    """Checkpoints in Postgres, encrypted; the expired ones are purged at start-up."""
    saver = postgres_checkpointer(
        postgres_conninfo(settings), get_secret("CHECKPOINT_SECRET").get_secret_value()
    )
    purged = purge_old_threads(saver, settings.retention.checkpoint_days)
    logger.info("checkpoints purged: %d", len(purged))
    return TicketWorkflow(saver, settings.budgets, maintenance)


def bot_api_key() -> str | None:
    """The bot is optional: without BOT_API_KEY its endpoints answer 503."""
    try:
        return get_secret("BOT_API_KEY").get_secret_value()
    except MissingSecretError:
        logger.warning("BOT_API_KEY not set: Telegram bot endpoints disabled")
        return None


def build_services(settings: Settings) -> Services:
    text_embedder, image_embedder = make_embedders(settings)
    stores = Stores(
        objects=make_object_store(settings),
        metadata=PostgresMetadataStore(postgres_conninfo(settings)),
        vectors=VectorIndex.postgres(
            postgres_params(settings),
            llama_embed_models(text_embedder, image_embedder),
            {"text": TEXT_DIM, "visual": IMAGE_DIM},
        ),
    )
    stores.metadata.ensure_schema()
    retriever = Retriever(
        stores.vectors, text_embedder, image_embedder, make_reranker(settings), settings.retrieval
    )
    registry = PromptRegistry(settings.prompts)
    maintenance = maintenance_factory(settings)
    assistant = Assistant(
        settings,
        make_backend(settings),
        registry,
        retriever,
        stores.metadata,
        maintenance=maintenance,
        tickets=ticket_workflow(settings, maintenance),
    )
    salt = get_secret("USER_HASH_SALT").get_secret_value()
    identity_store = PostgresIdentityStore(postgres_conninfo(settings))
    identity_store.ensure_schema()
    ing = settings.ingestion
    models = Models(
        text_embedder,
        image_embedder,
        make_ocr(ing.ocr_lang, ing.ocr_dpi),
        make_describer(settings, enabled=True),
    )
    return Services(
        settings=settings,
        users=DEMO_USERS,
        assistant=assistant,
        stores=stores,
        models=models,
        extraction=ExtractionSettings.from_settings(ing),
        upload_dir=UPLOAD_DIR,
        jwt_secret=get_secret("JWT_SECRET").get_secret_value(),
        demo_password=get_secret("DEMO_PASSWORD").get_secret_value(),
        user_hash_salt=salt,
        quota=RequestQuota(settings.budgets.user_requests_per_hour),
        gpu_quota=GpuQuota(settings.budgets.user_gpu_seconds_per_day),
        approval_secret=get_secret("APPROVAL_SECRET").get_secret_value(),
        identities=Identities(identity_store, salt),
        bot_api_key=bot_api_key(),
    )


def warm_up(services: Services) -> None:
    """Load the search models before the first question: loading takes tens of seconds on a CPU
    and must not count in the 60 s budget of a request. (The CLIP image encoder loads with the
    first photo.)"""
    retriever = services.assistant.retriever
    if retriever.text_embedder is not None and retriever.image_embedder is not None:
        retriever.text_embedder.embed_texts(["démarrage"])
        retriever.image_embedder.embed_texts(["démarrage"])
    if retriever.reranker is not None:
        retriever.reranker.score("démarrage", ["démarrage"])


def create_production_app() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    services = build_services(get_settings())
    warm_up(services)
    return create_app(services)
