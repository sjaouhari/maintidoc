"""P3: the ingestion pipeline with in-memory stores, Qdrant local mode and fake embedders."""

import json
from pathlib import Path
from typing import Any
from unittest import mock

import yaml
from PIL import Image
from qdrant_client import QdrantClient, models

from maintidoc.ingestion.embedders import FakeImageEmbedder, FakeTextEmbedder
from maintidoc.ingestion.extract import ExtractionSettings
from maintidoc.ingestion.pipeline import Models, Stores, ingest_corpus
from maintidoc.storage.metadata import MemoryMetadataStore
from maintidoc.storage.objects import MemoryObjectStore
from maintidoc.storage.vectors import INDEXED_FIELDS, VectorIndex


class FakeOcr:
    def image_to_text(self, image: Image.Image) -> str:
        return "texte lu par OCR CANARY-91C4"

    def image_to_blocks(self, image: Image.Image) -> list[str]:
        return ["FICHE D'INTERVENTION", "Repère équipement EQ-PC500-02"]


def make_stores() -> Stores:
    return Stores(MemoryObjectStore(), MemoryMetadataStore(), VectorIndex(QdrantClient(":memory:")))


def run(corpus_dir: Path, stores: Stores, text_dim: int = 1024) -> Any:
    models_ = Models(FakeTextEmbedder(text_dim), FakeImageEmbedder(), FakeOcr())
    return ingest_corpus(
        corpus_dir, ExtractionSettings(), 1, models_, stores, corpus_dir / "index_manifest.json"
    )


def payloads(stores: Stores, collection: str) -> list[dict[str, Any]]:
    points, _ = stores.vectors.client.scroll(collection, limit=10_000, with_payload=True)
    return [p.payload or {} for p in points]


def test_ingestion_fills_the_three_stores(
    small_corpus: Path, small_subset: list[tuple[str, str]]
) -> None:
    stores = make_stores()
    result = run(small_corpus, stores)
    assert sorted(result.indexed) == sorted(f"{d}@{v}" for d, v in small_subset)
    assert result.text_points > 0 and result.visual_points > 0

    text = payloads(stores, stores.vectors.text_collection)
    visual = payloads(stores, stores.vectors.visual_collection)
    assert {p["element_type"] for p in text} == {"paragraph", "table", "figure"}
    assert {p["element_type"] for p in visual} == {"page", "figure"}
    elec = [p for p in text if p["document_id"] == "schema_elec_cv55"]
    assert elec and all(p["access_groups"] == ["habilitation_electrique"] for p in elec)
    superseded = [p for p in text if p["document_id"] == "depannage_cv75"]
    assert superseded and all(p["doc_status"] == "superseded" for p in superseded)

    objects = stores.objects
    assert isinstance(objects, MemoryObjectStore)
    assert objects.exists("pdfs/depannage_pc200_v2.1.pdf")
    for payload in visual:
        assert objects.get(payload["image_key"]).startswith(b"\x89PNG")

    chunk = stores.metadata.get_element("depannage_pc200", "2.1", "table_2_1")
    assert chunk is not None and "80 °C" in chunk.text
    scan = stores.metadata.get_element("fiche_intervention_scan", "1.0", "para_1_2")
    assert scan is not None and scan.source == "ocr"

    manifest = json.loads((small_corpus / "index_manifest.json").read_text(encoding="utf-8"))
    assert (
        manifest["index_version"]
        == result.index_version
        == stores.metadata.get_state("index_version")
    )
    assert manifest["collections"] == {
        "text_chunks": result.text_points,
        "visual_elements": result.visual_points,
    }


def test_payload_indexes_are_created() -> None:
    client = QdrantClient(":memory:")
    with mock.patch.object(
        client, "create_payload_index", wraps=client.create_payload_index
    ) as spy:
        VectorIndex(client).recreate(8, 4)
    fields = {(c.args[0], c.args[1]) for c in spy.call_args_list}
    for collection in ("text_chunks", "visual_elements"):
        for field in ("access_groups", "equipment_models", "doc_status"):
            assert (collection, field) in fields
    assert all(
        c.kwargs["field_schema"] == models.PayloadSchemaType.KEYWORD for c in spy.call_args_list
    )
    assert len(spy.call_args_list) == 2 * len(INDEXED_FIELDS)


def test_second_run_is_idempotent(small_corpus: Path, small_subset: list[tuple[str, str]]) -> None:
    stores = make_stores()
    first = run(small_corpus, stores)
    second = run(small_corpus, stores)
    assert second.indexed == [] and len(second.skipped) == len(small_subset)
    assert (second.index_version, second.text_points, second.visual_points) == (
        first.index_version,
        first.text_points,
        first.visual_points,
    )


def test_changed_and_removed_documents(
    small_corpus: Path, small_subset: list[tuple[str, str]]
) -> None:
    stores = make_stores()
    first = run(small_corpus, stores)
    index_path = small_corpus / "docs_index.yaml"
    index = yaml.safe_load(index_path.read_text(encoding="utf-8"))
    index["documents"][0]["sha256"] = "0" * 64  # the first document "changed"
    removed = index["documents"].pop()  # the last one is gone
    index_path.write_text(yaml.safe_dump(index, allow_unicode=True), encoding="utf-8")

    second = run(small_corpus, stores)
    changed = index["documents"][0]
    assert second.indexed == [f"{changed['document_id']}@{changed['version']}"]
    assert second.removed == [f"{removed['document_id']}@{removed['version']}"]
    assert stores.vectors.count_document(removed["document_id"], removed["version"]) == 0
    assert stores.metadata.document_sha(removed["document_id"], removed["version"]) is None
    assert second.index_version != first.index_version


def test_new_embedder_rebuilds_everything(
    small_corpus: Path, small_subset: list[tuple[str, str]]
) -> None:
    stores = make_stores()
    run(small_corpus, stores)
    rebuilt = run(small_corpus, stores, text_dim=256)
    assert len(rebuilt.indexed) == len(small_subset)
    info = stores.vectors.client.get_collection(stores.vectors.text_collection)
    assert info.config.params.vectors.size == 256  # type: ignore[union-attr]


class RecordingText(FakeTextEmbedder):
    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self.log = log

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.log.append("text")
        return super().embed_texts(texts)

    def release(self) -> None:
        self.log.append("release text")


class RecordingImage(FakeImageEmbedder):
    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self.log = log

    def embed_images(self, images: list[Image.Image]) -> list[list[float]]:
        self.log.append("image")
        return super().embed_images(images)

    def release(self) -> None:
        self.log.append("release image")


def test_text_model_is_released_before_images_are_embedded(small_corpus: Path) -> None:
    """Low memory: BGE-M3 and CLIP are never needed at the same time (D-033)."""
    log: list[str] = []
    models_ = Models(RecordingText(log), RecordingImage(log), FakeOcr())
    ingest_corpus(
        small_corpus,
        ExtractionSettings(),
        1,
        models_,
        make_stores(),
        small_corpus / "index_manifest.json",
    )
    first_image = log.index("image")
    assert log.index("release text") < first_image
    assert "text" not in log[first_image:]
    assert log[-1] == "release image"
