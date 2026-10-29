"""Ingestion pipeline: PDF -> LlamaIndex documents -> files (MinIO), metadata (PostgreSQL),
vectors (PGVector through LlamaIndex).

Idempotent: a document whose checksum is unchanged is skipped (its metadata record is written
last, so a crash leaves no record and the document is ingested again); a changed document is
deleted then re-inserted; a document gone from the index is removed. Changing an embedder or the
extraction rules (the "configuration") rebuilds everything.
Only `docs_index.yaml` (document-level metadata) is read: never the ground-truth manifest.
Documents uploaded through the API (id prefix `televerse_`, D-040) are not in that index: the
corpus job leaves them alone, and `ingest_document` indexes them one at a time.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml
from llama_index.core.schema import Document
from PIL import Image

from maintidoc.ingestion.embedders import ImageEmbedder, TextEmbedder
from maintidoc.ingestion.extract import ExtractionSettings, OcrEngine
from maintidoc.ingestion.figures import FigureDescriber, with_description
from maintidoc.ingestion.reader import MaintiDocPDFReader, image_bytes
from maintidoc.schemas import Chunk, ElementRef
from maintidoc.storage.metadata import DocumentRecord, MetadataStore
from maintidoc.storage.objects import ObjectStore
from maintidoc.storage.vectors import VectorIndex, make_node

TEXT_TYPES = ("paragraph", "table", "figure")  # searched by text (figures through caption + OCR)
VISUAL_TYPES = ("page", "figure")  # searched by image
UPLOAD_PREFIX = "televerse_"  # document ids of the PDFs uploaded through the API


@dataclass(frozen=True)
class IngestionResult:
    index_version: str
    corpus_version: str
    indexed: list[str]
    skipped: list[str]
    removed: list[str]
    text_points: int
    visual_points: int


def _sha16(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def config_hash(extraction: ExtractionSettings, chunking_version: int, models: Models) -> str:
    return _sha16(
        {
            "extraction": asdict(extraction),
            "chunking_version": chunking_version,
            "text_embedder": models.text.name,
            "image_embedder": models.image.name,
            "figure_describer": models.describer.name if models.describer else "none",
        }
    )


def index_version(config: str, documents: list[dict[str, Any]]) -> str:
    """hash(corpus checksums + model revisions + chunking parameters)."""
    corpus = sorted((d["document_id"], d["version"], d["sha256"]) for d in documents)
    return _sha16({"config": config, "corpus": corpus})


def image_key(doc: dict[str, Any], element_type: str, element_id: str) -> str | None:
    folder = {"page": "pages", "figure": "figures"}.get(element_type)
    if folder is None:
        return None
    return f"{folder}/{doc['document_id']}/{doc['version']}/{element_id}.png"


def build_chunk(doc: dict[str, Any], element: Document) -> Chunk:
    """One validated chunk from a LlamaIndex document produced by the reader."""
    meta = element.metadata
    ref = ElementRef(
        document_id=doc["document_id"],
        document_version=doc["version"],
        page=meta["page"],
        element_id=meta["element_id"],
    )
    return Chunk(
        chunk_id=Chunk.make_id(ref),
        ref=ref,
        title=meta["title"] or doc["title"],
        element_type=meta["element_type"],
        equipment_family=doc["family"],
        equipment_models=doc["models"],
        access_groups=doc["access_groups"],
        doc_status=doc["status"],
        text=element.text,
        image_key=image_key(doc, meta["element_type"], meta["element_id"]),
        source=meta["source"],
    )


@dataclass(frozen=True)
class Stores:
    objects: ObjectStore
    metadata: MetadataStore
    vectors: VectorIndex


@dataclass(frozen=True)
class Models:
    text: TextEmbedder
    image: ImageEmbedder
    ocr: OcrEngine
    describer: FigureDescriber | None = None  # VLM figure descriptions (D-039); None: skipped


@dataclass(frozen=True)
class PendingDocument:
    """A document whose text is indexed and whose images still wait for CLIP (phase 2)."""

    doc: dict[str, Any]
    chunks: list[Chunk]
    images: dict[str, bytes]


def index_text(
    doc: dict[str, Any],
    corpus_dir: Path,
    extraction: ExtractionSettings,
    models: Models,
    stores: Stores,
) -> PendingDocument:
    """Phase 1: read with LlamaIndex, store the files, replace the document's text vectors."""
    pdf_path = corpus_dir / doc["file"]
    elements = MaintiDocPDFReader(extraction, models.ocr).load_data(pdf_path)
    chunks = [build_chunk(doc, element) for element in elements]
    images = {
        chunk.ref.element_id: png
        for chunk, element in zip(chunks, elements, strict=True)
        if (png := image_bytes(element)) is not None
    }
    if models.describer is not None:
        describer = models.describer
        chunks = [
            c.model_copy(
                update={
                    "text": with_description(
                        c.text, describer.describe(images[c.ref.element_id], c.text)
                    )
                }
            )
            if c.element_type == "figure" and c.ref.element_id in images
            else c
            for c in chunks
        ]

    stores.objects.put(f"pdfs/{pdf_path.name}", pdf_path.read_bytes(), "application/pdf")
    for chunk in chunks:
        png = images.get(chunk.ref.element_id)
        if png is not None and chunk.image_key is not None:
            stores.objects.put(chunk.image_key, png, "image/png")

    # The document title gives the embedder the model name ("... PC-200"), which the section
    # text alone does not always contain.
    text_chunks = [c for c in chunks if c.element_type in TEXT_TYPES and c.text.strip()]
    text_vectors = models.text.embed_texts([f"{doc['title']}\n{c.text}" for c in text_chunks])
    stores.vectors.delete_document(doc["document_id"], doc["version"])
    stores.vectors.add(
        "text",
        [
            make_node(c, doc["title"], v, "text")
            for c, v in zip(text_chunks, text_vectors, strict=True)
        ],
    )
    return PendingDocument(doc, chunks, images)


def index_visuals(pending: PendingDocument, models: Models, stores: Stores) -> None:
    """Phase 2: image vectors, then the metadata record (written last)."""
    doc, chunks, images = pending.doc, pending.chunks, pending.images
    visual_chunks = [
        c for c in chunks if c.element_type in VISUAL_TYPES and c.ref.element_id in images
    ]
    visual_vectors = models.image.embed_images(
        [Image.open(io.BytesIO(images[c.ref.element_id])) for c in visual_chunks]
    )
    stores.vectors.add(
        "visual",
        [
            make_node(c, doc["title"], v, "visual")
            for c, v in zip(visual_chunks, visual_vectors, strict=True)
        ],
    )
    record = DocumentRecord(
        document_id=doc["document_id"],
        version=doc["version"],
        title=doc["title"],
        doc_type=doc["doc_type"],
        status=doc["status"],
        family=doc["family"],
        models=doc["models"],
        access_groups=doc["access_groups"],
        object_key=f"pdfs/{Path(doc['file']).name}",
        sha256=doc["sha256"],
        pages=doc["pages"],
    )
    # Written last: after a crash, a document without its record is ingested again.
    stores.metadata.replace_document(record, chunks)


def ingest_corpus(
    corpus_dir: Path,
    extraction: ExtractionSettings,
    chunking_version: int,
    models: Models,
    stores: Stores,
    manifest_path: Path,
) -> IngestionResult:
    index = yaml.safe_load((corpus_dir / "docs_index.yaml").read_text(encoding="utf-8"))
    documents: list[dict[str, Any]] = index["documents"]
    stores.metadata.ensure_schema()
    config = config_hash(extraction, chunking_version, models)
    if stores.metadata.get_state("config_hash") != config:
        stores.vectors.clear()
        stores.metadata.clear()

    wanted = {(d["document_id"], d["version"]) for d in documents}
    removed = [
        key
        for key in stores.metadata.documents()
        if key not in wanted and not key[0].startswith(UPLOAD_PREFIX)
    ]
    for document_id, version in removed:
        stores.vectors.delete_document(document_id, version)
        stores.metadata.delete_document(document_id, version)

    indexed, skipped = [], []
    pending: list[PendingDocument] = []
    for doc in documents:
        key = (doc["document_id"], doc["version"])
        label = f"{key[0]}@{key[1]}"
        if stores.metadata.document_sha(*key) == doc["sha256"]:
            skipped.append(label)
            continue
        pending.append(index_text(doc, corpus_dir, extraction, models, stores))
        indexed.append(label)
    models.text.release()  # BGE-M3 leaves memory before CLIP is loaded
    for item in pending:
        index_visuals(item, models, stores)
    models.image.release()
    if models.describer is not None:
        models.describer.save()

    version = index_version(config, documents)
    for state_key, value in (
        ("config_hash", config),
        ("index_version", version),
        ("corpus_version", index["corpus_version"]),
    ):
        stores.metadata.set_state(state_key, value)
    result = IngestionResult(
        index_version=version,
        corpus_version=index["corpus_version"],
        indexed=indexed,
        skipped=skipped,
        removed=[f"{d}@{v}" for d, v in removed],
        text_points=stores.vectors.count("text"),
        visual_points=stores.vectors.count("visual"),
    )
    write_index_manifest(
        manifest_path, result, config, extraction, chunking_version, models, documents
    )
    return result


def ingest_document(
    doc: dict[str, Any],
    pdf_dir: Path,
    extraction: ExtractionSettings,
    models: Models,
    stores: Stores,
) -> int:
    """Index one uploaded document (D-040) with the same steps as the corpus; returns the number
    of elements. The models stay loaded: the API keeps answering questions."""
    pending = index_text(doc, pdf_dir, extraction, models, stores)
    index_visuals(pending, models, stores)
    previous = stores.metadata.get_state("index_version") or ""
    added = f"{doc['document_id']}@{doc['version']}:{doc['sha256']}"
    stores.metadata.set_state("index_version", _sha16({"previous": previous, "added": added}))
    return len(pending.chunks)


def write_index_manifest(
    path: Path,
    result: IngestionResult,
    config: str,
    extraction: ExtractionSettings,
    chunking_version: int,
    models: Models,
    documents: list[dict[str, Any]],
) -> None:
    manifest = {
        "index_version": result.index_version,
        "corpus_version": result.corpus_version,
        "config_hash": config,
        "embedders": {"text": models.text.name, "image": models.image.name},
        "chunking_version": chunking_version,
        "extraction": asdict(extraction),
        "ocr": type(models.ocr).__name__,
        "figure_describer": models.describer.name if models.describer else None,
        "vector_store": "pgvector (LlamaIndex)",
        "collections": {"text_chunks": result.text_points, "visual_elements": result.visual_points},
        "documents": [
            {"document_id": d["document_id"], "version": d["version"], "sha256": d["sha256"]}
            for d in documents
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
