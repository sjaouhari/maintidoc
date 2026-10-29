"""The ingestion pipeline with in-memory stores (LlamaIndex SimpleVectorStore), fake embedders."""

import json
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from maintidoc.agent.prompts import PromptRegistry
from maintidoc.config import load_settings
from maintidoc.ingestion.embedders import FakeImageEmbedder, FakeTextEmbedder, llama_embed_models
from maintidoc.ingestion.extract import ExtractionSettings
from maintidoc.ingestion.figures import GENERATED_LABEL, FigureDescriber
from maintidoc.ingestion.pipeline import (
    UPLOAD_PREFIX,
    Models,
    Stores,
    ingest_corpus,
    ingest_document,
)
from maintidoc.ingestion.reader import MaintiDocPDFReader, image_bytes
from maintidoc.storage.metadata import MemoryMetadataStore
from maintidoc.storage.objects import MemoryObjectStore
from maintidoc.storage.vectors import ALL_MODELS, Kind, VectorIndex
from maintidoc.vlm.mock import MockBackend

SETTINGS = load_settings(environ={})


class FakeOcr:
    def image_to_text(self, image: Image.Image) -> str:
        return "texte lu par OCR CANARY-91C4"

    def image_to_blocks(self, image: Image.Image) -> list[str]:
        return ["FICHE D'INTERVENTION", "Repère équipement EQ-PC500-02"]


def make_stores() -> Stores:
    embed = llama_embed_models(FakeTextEmbedder(), FakeImageEmbedder())
    return Stores(MemoryObjectStore(), MemoryMetadataStore(), VectorIndex.memory(embed))


def run(corpus_dir: Path, stores: Stores, text_embedder: FakeTextEmbedder | None = None) -> Any:
    models_ = Models(text_embedder or FakeTextEmbedder(), FakeImageEmbedder(), FakeOcr())
    return ingest_corpus(
        corpus_dir, ExtractionSettings(), 1, models_, stores, corpus_dir / "index_manifest.json"
    )


def stored(stores: Stores, kind: Kind) -> list[dict[str, Any]]:
    """Metadata of every node stored in a collection (the in-memory docstore keeps the nodes)."""
    docs = stores.vectors.index(kind).docstore.docs.values()
    return [{**d.metadata, "_class": type(d).__name__} for d in docs]


def test_reader_returns_llamaindex_documents(corpus: Path) -> None:
    reader = MaintiDocPDFReader(ExtractionSettings(), FakeOcr())
    documents = reader.load_data(
        corpus / "pdfs" / "manuel_pc200_v3.0.pdf", {"document_id": "manuel_pc200"}
    )
    kinds = {type(d).__name__ for d in documents}
    assert kinds == {"Document", "ImageDocument"}
    figure = next(d for d in documents if d.metadata["element_type"] == "figure")
    png = image_bytes(figure)
    assert png is not None and png.startswith(b"\x89PNG")
    assert all(d.metadata["document_id"] == "manuel_pc200" for d in documents)
    assert (
        image_bytes(next(d for d in documents if d.metadata["element_type"] == "paragraph")) is None
    )


def test_ingestion_fills_the_three_stores(
    small_corpus: Path, small_subset: list[tuple[str, str]]
) -> None:
    stores = make_stores()
    result = run(small_corpus, stores)
    assert sorted(result.indexed) == sorted(f"{d}@{v}" for d, v in small_subset)
    assert result.text_points > 0 and result.visual_points > 0

    text, visual = stored(stores, "text"), stored(stores, "visual")
    assert len(text) == result.text_points and len(visual) == result.visual_points
    assert {p["element_type"] for p in text} == {"paragraph", "table", "figure"}
    assert {p["element_type"] for p in visual} == {"page", "figure"}
    assert {p["_class"] for p in text} == {"TextNode"} and {p["_class"] for p in visual} == {
        "ImageNode"
    }
    elec = [p for p in text if p["document_id"] == "schema_elec_cv55"]
    assert elec and all(p["access_groups"] == ["habilitation_electrique"] for p in elec)
    assert all(p["model_scope"] == ["CV-55"] for p in elec)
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


def test_general_documents_get_the_all_models_scope(corpus: Path, tmp_path: Path) -> None:
    index = yaml.safe_load((corpus / "docs_index.yaml").read_text(encoding="utf-8"))
    index["documents"] = [d for d in index["documents"] if d["document_id"] == "consignation"]
    (tmp_path / "pdfs").mkdir()
    (tmp_path / "pdfs" / Path(index["documents"][0]["file"]).name).write_bytes(
        (corpus / index["documents"][0]["file"]).read_bytes()
    )
    (tmp_path / "docs_index.yaml").write_text(
        yaml.safe_dump(index, allow_unicode=True), encoding="utf-8"
    )
    stores = make_stores()
    run(tmp_path, stores)
    assert {tuple(p["model_scope"]) for p in stored(stores, "text")} == {(ALL_MODELS,)}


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
    removed_nodes = sum(
        1 for p in stored(stores, "text") if p["document_id"] == removed["document_id"]
    )

    second = run(small_corpus, stores)
    changed = index["documents"][0]
    assert second.indexed == [f"{changed['document_id']}@{changed['version']}"]
    assert second.removed == [f"{removed['document_id']}@{removed['version']}"]
    assert not [p for p in stored(stores, "text") if p["document_id"] == removed["document_id"]]
    assert stores.metadata.document_sha(removed["document_id"], removed["version"]) is None
    # The changed document was replaced (not duplicated), the removed one is gone.
    assert removed_nodes > 0 and second.text_points == first.text_points - removed_nodes
    assert second.index_version != first.index_version


class RenamedText(FakeTextEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.name = "fake-text-v2"


def test_new_embedder_rebuilds_everything(
    small_corpus: Path, small_subset: list[tuple[str, str]]
) -> None:
    stores = make_stores()
    first = run(small_corpus, stores)
    rebuilt = run(small_corpus, stores, RenamedText())
    assert len(rebuilt.indexed) == len(small_subset)
    assert rebuilt.text_points == first.text_points  # replaced, not duplicated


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


def describer(backend: MockBackend, cache: Path) -> FigureDescriber:
    return FigureDescriber(backend, PromptRegistry(SETTINGS.prompts), SETTINGS, cache)


def run_with(corpus_dir: Path, stores: Stores, figure_describer: FigureDescriber) -> Any:
    models_ = Models(FakeTextEmbedder(), FakeImageEmbedder(), FakeOcr(), figure_describer)
    return ingest_corpus(
        corpus_dir, ExtractionSettings(), 1, models_, stores, corpus_dir / "index_manifest.json"
    )


def stored_figure_texts(stores: Stores) -> list[str]:
    docs = stores.vectors.index("text").docstore.docs.values()
    return [d.get_content() for d in docs if d.metadata["element_type"] == "figure"]


def test_figures_get_a_generated_description_cached_once(small_corpus: Path) -> None:
    """D-039: the VLM describes each figure once; the description is labeled as generated."""
    cache = small_corpus / "figure_descriptions.json"
    backend = MockBackend(limits=SETTINGS.vlm)
    stores = make_stores()
    run_with(small_corpus, stores, describer(backend, cache))
    figures = stored_figure_texts(stores)
    assert figures and all(GENERATED_LABEL in text for text in figures)
    assert backend.calls and all(c.purpose == "figure_description" for c in backend.calls)
    assert all(len(c.images) == 1 for c in backend.calls)

    again = MockBackend(default=lambda request: "pas du JSON", limits=SETTINGS.vlm)
    run_with(small_corpus, make_stores(), describer(again, cache))
    assert again.calls == []  # every figure came from the cache


def test_a_failed_description_keeps_the_figure_indexed(small_corpus: Path) -> None:
    broken = MockBackend(default=lambda request: "pas du JSON", limits=SETTINGS.vlm)
    figure_describer = describer(broken, small_corpus / "cache.json")
    stores = make_stores()
    run_with(small_corpus, stores, figure_describer)
    figures = stored_figure_texts(stores)
    assert figures and not any(GENERATED_LABEL in text for text in figures)
    assert figure_describer.failures > 0


def test_uploaded_document_survives_the_corpus_job(small_corpus: Path, corpus: Path) -> None:
    stores = make_stores()
    run(small_corpus, stores)
    index = yaml.safe_load((corpus / "docs_index.yaml").read_text(encoding="utf-8"))
    source = next(d for d in index["documents"] if d["document_id"] == "manuel_pc200")
    upload = {
        **source,
        "document_id": f"{UPLOAD_PREFIX}manuel_essai",
        "title": "Manuel chargé (essai)",
        "doc_type": "televerse",
    }
    before = stores.metadata.get_state("index_version")
    elements = ingest_document(
        upload,
        corpus,
        ExtractionSettings(),
        Models(FakeTextEmbedder(), FakeImageEmbedder(), FakeOcr()),
        stores,
    )
    assert elements > 0 and stores.metadata.get_state("index_version") != before
    second = run(small_corpus, stores)
    assert second.removed == []
    assert stores.metadata.document_sha(upload["document_id"], upload["version"]) is not None
