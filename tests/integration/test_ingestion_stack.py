"""Ingestion and search on the real stack: PostgreSQL + pgvector (LlamaIndex) and MinIO.

The pipeline runs on four documents with the fake embedders, into vector tables prefixed with
`test_`, the PostgreSQL schema `maintidoc_test` and the bucket `maintidoc-test`, so the real
index is never touched.
"""

from pathlib import Path

import psycopg
import pytest
from PIL import Image

from maintidoc.auth.users import DEMO_USERS
from maintidoc.config import Settings
from maintidoc.ingestion.embedders import (
    IMAGE_DIM,
    TEXT_DIM,
    FakeImageEmbedder,
    FakeTextEmbedder,
    llama_embed_models,
)
from maintidoc.ingestion.extract import ExtractionSettings
from maintidoc.ingestion.pipeline import IngestionResult, Models, Stores, ingest_corpus
from maintidoc.retrieval.search import search
from maintidoc.storage.metadata import PostgresMetadataStore, postgres_conninfo, postgres_params
from maintidoc.storage.objects import make_object_store
from maintidoc.storage.vectors import VectorIndex

pytestmark = pytest.mark.integration


class FakeOcr:
    def image_to_text(self, image: Image.Image) -> str:
        return "lu par OCR"

    def image_to_blocks(self, image: Image.Image) -> list[str]:
        return ["FICHE D'INTERVENTION", "Repère équipement EQ-PC500-02"]


@pytest.fixture()
def stores(stack_settings: Settings) -> Stores:
    metadata = PostgresMetadataStore(postgres_conninfo(stack_settings), schema="maintidoc_test")
    metadata.ensure_schema()
    metadata.set_state("config_hash", "force-rebuild")  # start every test from an empty index
    vectors = VectorIndex.postgres(
        postgres_params(stack_settings),
        llama_embed_models(FakeTextEmbedder(), FakeImageEmbedder()),
        {"text": TEXT_DIM, "visual": IMAGE_DIM},
        prefix="test_",
    )
    return Stores(make_object_store(stack_settings, bucket="maintidoc-test"), metadata, vectors)


def run(corpus_dir: Path, stores: Stores) -> IngestionResult:
    models = Models(FakeTextEmbedder(), FakeImageEmbedder(), FakeOcr())
    return ingest_corpus(
        corpus_dir, ExtractionSettings(), 1, models, stores, corpus_dir / "index_manifest.json"
    )


def test_ingestion_on_the_real_stores(
    small_corpus: Path, stores: Stores, stack_settings: Settings
) -> None:
    result = run(small_corpus, stores)
    assert len(result.indexed) == 4 and result.text_points > 0 and result.visual_points > 0

    with psycopg.connect(postgres_conninfo(stack_settings)) as conn:
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT indexdef FROM pg_indexes WHERE tablename = 'data_test_text_chunks'"
            )
        }
    assert any("USING hnsw" in i and "vector_cosine_ops" in i for i in indexes)
    assert any("USING gin" in i and "access_groups" in i for i in indexes)
    assert any("USING gin" in i and "model_scope" in i for i in indexes)

    chunk = stores.metadata.get_element("depannage_pc200", "2.1", "table_2_1")
    assert chunk is not None and "80 °C" in chunk.text
    assert chunk.access_groups == ["maint_pompes"]
    figure = stores.metadata.get_element("depannage_pc200", "2.1", "figure_1_1")
    assert figure is not None and figure.image_key is not None
    assert stores.objects.get(figure.image_key).startswith(b"\x89PNG")
    assert stores.objects.exists("pdfs/depannage_pc200_v2.1.pdf")
    scan = stores.metadata.get_element("fiche_intervention_scan", "1.0", "para_1_2")
    assert scan is not None and scan.source == "ocr"


def test_access_filter_in_postgres(small_corpus: Path, stores: Stores) -> None:
    """The SQL filter of PGVector gives the same answers as the in-memory one."""
    run(small_corpus, stores)
    vector = FakeTextEmbedder().embed_texts(["voyant TEMP orange alarme"])[0]
    compressors = search(stores.vectors, "text", vector, DEMO_USERS["tech.compresseurs"], 50)
    assert compressors and all(
        "maint_compresseurs" in h.payload["access_groups"] for h in compressors
    )
    assert not [h for h in compressors if h.payload["document_id"] == "schema_elec_cv55"]
    # In this four-document subset, only the PC-200 guide covers the PC-200 (no general document).
    pc200 = search(stores.vectors, "text", vector, DEMO_USERS["resp.maintenance"], 50, ["PC-200"])
    assert pc200 and {h.payload["document_id"] for h in pc200} == {"depannage_pc200"}
    # LlamaIndex overwrites `document_id` in the stored filter metadata, not in the returned node.
    assert all(h.payload["document_id"] == h.chunk_id.split("@")[0] for h in pc200)


def test_reingestion_is_idempotent_on_the_real_stores(small_corpus: Path, stores: Stores) -> None:
    first = run(small_corpus, stores)
    second = run(small_corpus, stores)
    assert second.indexed == [] and len(second.skipped) == 4
    assert (second.text_points, second.visual_points) == (first.text_points, first.visual_points)
    assert stores.metadata.get_state("index_version") == second.index_version
