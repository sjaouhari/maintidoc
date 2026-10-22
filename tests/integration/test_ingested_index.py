"""Checks on the real index built by `make ingest` (Tesseract + real or fake embedders)."""

import json

import pytest

from maintidoc.config import REPO_ROOT, Settings
from maintidoc.ingestion.embedders import (
    IMAGE_DIM,
    TEXT_DIM,
    FakeImageEmbedder,
    FakeTextEmbedder,
    llama_embed_models,
)
from maintidoc.storage.metadata import PostgresMetadataStore, postgres_conninfo, postgres_params
from maintidoc.storage.vectors import VectorIndex

pytestmark = pytest.mark.integration
INDEX_MANIFEST = REPO_ROOT / "data" / "index" / "index_manifest.json"


@pytest.fixture(scope="module")
def metadata(stack_settings: Settings) -> PostgresMetadataStore:
    store = PostgresMetadataStore(postgres_conninfo(stack_settings))
    store.ensure_schema()
    if store.get_state("index_version") is None or not INDEX_MANIFEST.exists():
        pytest.skip("no index yet: run `make ingest` first")
    return store


def test_index_manifest_matches_the_stores(
    metadata: PostgresMetadataStore, stack_settings: Settings
) -> None:
    manifest = json.loads(INDEX_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["index_version"] == metadata.get_state("index_version")
    assert manifest["ocr"] == "TesseractOcr"
    index = VectorIndex.postgres(  # the fake embedders are only used to open the tables
        postgres_params(stack_settings),
        llama_embed_models(FakeTextEmbedder(), FakeImageEmbedder()),
        {"text": TEXT_DIM, "visual": IMAGE_DIM},
    )
    assert manifest["collections"] == {
        "text_chunks": index.count("text"),
        "visual_elements": index.count("visual"),
    }
    assert len(metadata.documents()) == 38


def test_ocr_fallback_read_the_scanned_sheet(metadata: PostgresMetadataStore) -> None:
    """The scan has no text layer: its text, including the sticky note, comes from Tesseract."""
    paragraph = metadata.get_element("fiche_intervention_scan", "1.0", "para_1_1")
    assert paragraph is not None and paragraph.source == "ocr"
    page = metadata.get_element("fiche_intervention_scan", "1.0", "page_1")
    assert page is not None and "EQ-PC500-02" in page.text
    figure = metadata.get_element("fiche_intervention_scan", "1.0", "figure_1_1")
    assert figure is not None and figure.source == "ocr"
    assert "CANARY-91C4" in figure.text.replace(" ", "")
