"""`make ingest`: index the generated corpus into MinIO, PostgreSQL and PGVector (LlamaIndex)."""

from __future__ import annotations

import argparse

from maintidoc.config import REPO_ROOT, get_settings
from maintidoc.ingestion.embedders import IMAGE_DIM, TEXT_DIM, llama_embed_models, make_embedders
from maintidoc.ingestion.extract import ExtractionSettings
from maintidoc.ingestion.ocr import NoOcr, make_ocr
from maintidoc.ingestion.pipeline import Models, Stores, ingest_corpus
from maintidoc.storage.metadata import PostgresMetadataStore, postgres_conninfo, postgres_params
from maintidoc.storage.objects import make_object_store
from maintidoc.storage.vectors import VectorIndex

INDEX_MANIFEST = REPO_ROOT / "data" / "index" / "index_manifest.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Indexe le corpus généré (MinIO, PostgreSQL, PGVector)."
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="autoriser l'absence de Tesseract (les pages numérisées resteront sans texte)",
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
    extraction = ExtractionSettings(
        ocr_min_chars=ing.ocr_min_chars,
        ocr_dpi=ing.ocr_dpi,
        page_dpi=ing.page_dpi,
        figure_dpi=ing.figure_dpi,
        margin_pt=ing.margin_pt,
    )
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
        Models(text_embedder, image_embedder, ocr),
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
