"""`make ingest`: index the generated corpus into MinIO, PostgreSQL and PGVector (LlamaIndex)."""

from __future__ import annotations

import argparse

from maintidoc.agent.prompts import PromptRegistry
from maintidoc.config import REPO_ROOT, Settings, get_settings
from maintidoc.ingestion.embedders import IMAGE_DIM, TEXT_DIM, llama_embed_models, make_embedders
from maintidoc.ingestion.extract import ExtractionSettings
from maintidoc.ingestion.figures import FigureDescriber
from maintidoc.ingestion.ocr import NoOcr, make_ocr
from maintidoc.ingestion.pipeline import Models, Stores, ingest_corpus
from maintidoc.storage.metadata import PostgresMetadataStore, postgres_conninfo, postgres_params
from maintidoc.storage.objects import make_object_store
from maintidoc.storage.vectors import VectorIndex
from maintidoc.vlm.factory import make_backend

INDEX_MANIFEST = REPO_ROOT / "data" / "index" / "index_manifest.json"
FIGURE_CACHE = REPO_ROOT / "data" / "index" / "figure_descriptions.json"


def make_describer(settings: Settings, enabled: bool) -> FigureDescriber | None:
    """Figure descriptions need a real VLM (Kaggle or Ollama): the mock would index made-up text."""
    if not enabled or settings.vlm.backend == "mock":
        return None
    return FigureDescriber(
        make_backend(settings), PromptRegistry(settings.prompts), settings, FIGURE_CACHE
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Indexe le corpus généré (MinIO, PostgreSQL, PGVector)."
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="autoriser l'absence de Tesseract (les pages numérisées resteront sans texte)",
    )
    parser.add_argument(
        "--no-figure-descriptions",
        action="store_true",
        help="ne pas générer de descriptions des figures, même avec un VLM réel configuré",
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    ing = settings.ingestion

    ocr = make_ocr(ing.ocr_lang, ing.ocr_dpi)
    if isinstance(ocr, NoOcr) and not args.no_ocr:
        parser.error(
            "Tesseract est introuvable : lancez l'ingestion dans Docker (make ingest) "
            "ou passez --no-ocr."
        )
    text_embedder, image_embedder = make_embedders(settings)
    extraction = ExtractionSettings.from_settings(ing)
    stores = Stores(
        objects=make_object_store(settings),
        metadata=PostgresMetadataStore(postgres_conninfo(settings)),
        vectors=VectorIndex.postgres(
            postgres_params(settings),
            llama_embed_models(text_embedder, image_embedder),
            {"text": TEXT_DIM, "visual": IMAGE_DIM},
        ),
    )
    result = ingest_corpus(
        REPO_ROOT / settings.corpus.output_dir,
        extraction,
        ing.chunking_version,
        Models(
            text_embedder,
            image_embedder,
            ocr,
            make_describer(settings, not args.no_figure_descriptions),
        ),
        stores,
        INDEX_MANIFEST,
    )
    print(
        f"Index {result.index_version} (corpus {result.corpus_version}) : "
        f"{len(result.indexed)} documents indexés, {len(result.skipped)} inchangés, "
        f"{len(result.removed)} supprimés ; "
        f"{result.text_points} passages, {result.visual_points} éléments visuels."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
