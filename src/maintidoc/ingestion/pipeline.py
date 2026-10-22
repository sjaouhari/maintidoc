"""Ingestion pipeline: PDF -> elements -> files (MinIO), metadata (PostgreSQL), vectors (Qdrant).

Idempotent: a document whose checksum is unchanged and whose vectors are present is skipped;
a changed document is deleted then re-inserted; a document gone from the index is removed.
Changing an embedder or the extraction rules (the "configuration") rebuilds everything.
Only `docs_index.yaml` (document-level metadata) is read: never the ground-truth manifest.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from maintidoc.ingestion.embedders import ImageEmbedder, TextEmbedder
from maintidoc.ingestion.extract import (
    ExtractedElement,
    ExtractionSettings,
    OcrEngine,
    extract_document,
)
from maintidoc.schemas import Chunk, ElementRef
from maintidoc.storage.metadata import DocumentRecord, MetadataStore
from maintidoc.storage.objects import ObjectStore
from maintidoc.storage.vectors import IndexedPoint, VectorIndex, chunk_payload

TEXT_TYPES = ("paragraph", "table", "figure")  # searched by text (figures through caption + OCR)
VISUAL_TYPES = ("page", "figure")  # searched by image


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


def config_hash(
    extraction: ExtractionSettings, chunking_version: int, text: TextEmbedder, image: ImageEmbedder
) -> str:
    return _sha16(
        {
            "extraction": asdict(extraction),
            "chunking_version": chunking_version,
            "text_embedder": text.name,
            "image_embedder": image.name,
        }
    )


def index_version(config: str, documents: list[dict[str, Any]]) -> str:
    """hash(corpus checksums + model revisions + chunking parameters)."""
    corpus = sorted((d["document_id"], d["version"], d["sha256"]) for d in documents)
    return _sha16({"config": config, "corpus": corpus})


def image_key(doc: dict[str, Any], element: ExtractedElement) -> str | None:
    folder = {"page": "pages", "figure": "figures"}.get(element.element_type)
    return (
        None
        if folder is None
        else f"{folder}/{doc['document_id']}/{doc['version']}/{element.element_id}.png"
    )


def build_chunks(doc: dict[str, Any], elements: list[ExtractedElement]) -> list[Chunk]:
    chunks = []
    for element in elements:
        ref = ElementRef(
            document_id=doc["document_id"],
            document_version=doc["version"],
            page=element.page,
            element_id=element.element_id,
        )
        chunks.append(
            Chunk(
                chunk_id=Chunk.make_id(ref),
                ref=ref,
                title=element.title or doc["title"],
                element_type=element.element_type,
                equipment_family=doc["family"],
                equipment_models=doc["models"],
                access_groups=doc["access_groups"],
                doc_status=doc["status"],
                text=element.text,
                image_key=image_key(doc, element),
                source=element.source,
            )
        )
    return chunks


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
    """Phase 1: extract, store the files, replace the document's text vectors."""
    pdf_path = corpus_dir / doc["file"]
    elements = extract_document(pdf_path, extraction, models.ocr)
    chunks = build_chunks(doc, elements)
    images = {e.element_id: e.image_png for e in elements if e.image_png is not None}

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
    stores.vectors.upsert(
        stores.vectors.text_collection,
        [
            IndexedPoint(c.chunk_id, v, chunk_payload(c, doc["title"]))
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
    stores.vectors.upsert(
        stores.vectors.visual_collection,
        [
            IndexedPoint(c.chunk_id, v, chunk_payload(c, doc["title"]))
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
    config = config_hash(extraction, chunking_version, models.text, models.image)
    if stores.metadata.get_state("config_hash") != config:
        stores.vectors.recreate(models.text.dim, models.image.dim)
        stores.metadata.clear()
    else:
        stores.vectors.ensure(models.text.dim, models.image.dim)

    wanted = {(d["document_id"], d["version"]) for d in documents}
    removed = [key for key in stores.metadata.documents() if key not in wanted]
    for document_id, version in removed:
        stores.vectors.delete_document(document_id, version)
        stores.metadata.delete_document(document_id, version)

    indexed, skipped = [], []
    pending: list[PendingDocument] = []
    for doc in documents:
        key = (doc["document_id"], doc["version"])
        label = f"{key[0]}@{key[1]}"
        unchanged = stores.metadata.document_sha(*key) == doc["sha256"]
        if unchanged and stores.vectors.count_document(*key) > 0:
            skipped.append(label)
            continue
        pending.append(index_text(doc, corpus_dir, extraction, models, stores))
        indexed.append(label)
    models.text.release()  # BGE-M3 leaves memory before CLIP is loaded
    for item in pending:
        index_visuals(item, models, stores)
    models.image.release()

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
        text_points=stores.vectors.count(stores.vectors.text_collection),
        visual_points=stores.vectors.count(stores.vectors.visual_collection),
    )
    write_index_manifest(
        manifest_path, result, config, extraction, chunking_version, models, documents
    )
    return result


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
