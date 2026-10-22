"""P3 on the real stack: Qdrant, PostgreSQL and MinIO, with isolated test names.

The pipeline runs on four documents with the fake embedders, into collections prefixed with
`test_`, the PostgreSQL schema `maintidoc_test` and the bucket `maintidoc-test`, so the real
index is never touched.
"""

from pathlib import Path

import pytest
from PIL import Image
from qdrant_client import QdrantClient

from maintidoc.config import Settings
from maintidoc.ingestion.embedders import FakeImageEmbedder, FakeTextEmbedder
from maintidoc.ingestion.extract import ExtractionSettings
from maintidoc.ingestion.pipeline import IngestionResult, Models, Stores, ingest_corpus
from maintidoc.storage.metadata import PostgresMetadataStore, postgres_conninfo
from maintidoc.storage.objects import make_object_store
from maintidoc.storage.vectors import INDEXED_FIELDS, VectorIndex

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
    return Stores(
        objects=make_object_store(stack_settings, bucket="maintidoc-test"),
        metadata=metadata,
        vectors=VectorIndex(QdrantClient(url=stack_settings.services.qdrant_url), prefix="test_"),
    )


def run(corpus_dir: Path, stores: Stores) -> IngestionResult:
    models = Models(FakeTextEmbedder(), FakeImageEmbedder(), FakeOcr())
    return ingest_corpus(
        corpus_dir, ExtractionSettings(), 1, models, stores, corpus_dir / "index_manifest.json"
    )


def test_ingestion_on_the_real_stores(small_corpus: Path, stores: Stores) -> None:
    result = run(small_corpus, stores)
    assert len(result.indexed) == 4

    client = stores.vectors.client
    for collection in (stores.vectors.text_collection, stores.vectors.visual_collection):
        schema = client.get_collection(collection).payload_schema
        assert set(INDEXED_FIELDS) <= set(schema), collection  # real payload indexes

    chunk = stores.metadata.get_element("depannage_pc200", "2.1", "table_2_1")
    assert chunk is not None and "80 °C" in chunk.text
    assert chunk.access_groups == ["maint_pompes"]
    figure = stores.metadata.get_element("depannage_pc200", "2.1", "figure_1_1")
    assert figure is not None and figure.image_key is not None
    assert stores.objects.get(figure.image_key).startswith(b"\x89PNG")
    assert stores.objects.exists("pdfs/depannage_pc200_v2.1.pdf")
    scan = stores.metadata.get_element("fiche_intervention_scan", "1.0", "para_1_2")
    assert scan is not None and scan.source == "ocr"


def test_reingestion_is_idempotent_on_the_real_stores(small_corpus: Path, stores: Stores) -> None:
    first = run(small_corpus, stores)
    second = run(small_corpus, stores)
    assert second.indexed == [] and len(second.skipped) == 4
    assert (second.text_points, second.visual_points) == (first.text_points, first.visual_points)
    assert stores.metadata.get_state("index_version") == second.index_version
