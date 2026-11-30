"""Production wiring of the API: real stores, embedders, reranker and the configured VLM.

Started with `uvicorn --factory maintidoc.api.main:create_production_app` (see `make api`).
Secrets are read from the environment here, once, at start-up (hard rule 7).
"""

from __future__ import annotations

import logging

from fastapi import FastAPI

from maintidoc.agent.prompts import PromptRegistry
from maintidoc.agent.service import Assistant
from maintidoc.api.app import Services, create_app
from maintidoc.api.quotas import RequestQuota
from maintidoc.auth.users import DEMO_USERS
from maintidoc.config import REPO_ROOT, Settings, get_secret, get_settings
from maintidoc.ingestion.embedders import IMAGE_DIM, TEXT_DIM, llama_embed_models, make_embedders
from maintidoc.ingestion.extract import ExtractionSettings
from maintidoc.ingestion.ocr import make_ocr
from maintidoc.ingestion.pipeline import Models, Stores
from maintidoc.ingestion.run import make_describer
from maintidoc.retrieval.rerank import make_reranker
from maintidoc.retrieval.retriever import Retriever
from maintidoc.storage.metadata import PostgresMetadataStore, postgres_conninfo, postgres_params
from maintidoc.storage.objects import make_object_store
from maintidoc.storage.vectors import VectorIndex
from maintidoc.vlm.factory import make_backend

UPLOAD_DIR = REPO_ROOT / "data" / "uploads"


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
    assistant = Assistant(settings, make_backend(settings), registry, retriever, stores.metadata)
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
        user_hash_salt=get_secret("USER_HASH_SALT").get_secret_value(),
        quota=RequestQuota(settings.budgets.user_requests_per_hour),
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
