"""Qdrant collections: `text_chunks` (BGE-M3) and `visual_elements` (CLIP).

This module only writes. Searching is done by the single ACL-enforcing function of the retrieval
package (P4), so no code path can query the index without the access filter.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient, models

from maintidoc.schemas import Chunk

TEXT_COLLECTION = "text_chunks"
VISUAL_COLLECTION = "visual_elements"
# Payload fields used in filters: access control, model filter, document status, re-indexing.
INDEXED_FIELDS = (
    "access_groups",
    "equipment_models",
    "doc_status",
    "document_id",
    "document_version",
)


def point_id(chunk_id: str) -> str:
    """Stable point id: upserting the same element twice replaces it (idempotent ingestion)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"maintidoc:{chunk_id}"))


def chunk_payload(chunk: Chunk, document_title: str) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.ref.document_id,
        "document_version": chunk.ref.document_version,
        "page": chunk.ref.page,
        "element_id": chunk.ref.element_id,
        "element_type": chunk.element_type,
        "title": chunk.title,
        "text": chunk.text,
        "document_title": document_title,
        "equipment_family": chunk.equipment_family,
        "equipment_models": chunk.equipment_models,
        "access_groups": chunk.access_groups,
        "doc_status": chunk.doc_status,
        "image_key": chunk.image_key,
        "source": chunk.source,
    }


@dataclass(frozen=True)
class IndexedPoint:
    chunk_id: str
    vector: list[float]
    payload: dict[str, Any]


class VectorIndex:
    def __init__(self, client: QdrantClient, prefix: str = "") -> None:
        self.client = client
        self.text_collection = prefix + TEXT_COLLECTION
        self.visual_collection = prefix + VISUAL_COLLECTION

    def _create(self, name: str, dim: int) -> None:
        self.client.create_collection(
            name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
        )
        for field in INDEXED_FIELDS:
            self.client.create_payload_index(
                name, field, field_schema=models.PayloadSchemaType.KEYWORD
            )

    def recreate(self, text_dim: int, image_dim: int) -> None:
        for name, dim in ((self.text_collection, text_dim), (self.visual_collection, image_dim)):
            if self.client.collection_exists(name):
                self.client.delete_collection(name)
            self._create(name, dim)

    def ensure(self, text_dim: int, image_dim: int) -> None:
        for name, dim in ((self.text_collection, text_dim), (self.visual_collection, image_dim)):
            if not self.client.collection_exists(name):
                self._create(name, dim)

    @staticmethod
    def _document_filter(document_id: str, version: str) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id", match=models.MatchValue(value=document_id)
                ),
                models.FieldCondition(
                    key="document_version", match=models.MatchValue(value=version)
                ),
            ]
        )

    def delete_document(self, document_id: str, version: str) -> None:
        selector = models.FilterSelector(filter=self._document_filter(document_id, version))
        for name in (self.text_collection, self.visual_collection):
            self.client.delete(name, points_selector=selector)

    def count_document(self, document_id: str, version: str) -> int:
        flt = self._document_filter(document_id, version)
        return sum(
            self.client.count(name, count_filter=flt, exact=True).count
            for name in (self.text_collection, self.visual_collection)
        )

    def upsert(self, collection: str, points: list[IndexedPoint]) -> None:
        for start in range(0, len(points), 128):
            batch = points[start : start + 128]
            self.client.upsert(
                collection,
                points=[
                    models.PointStruct(id=point_id(p.chunk_id), vector=p.vector, payload=p.payload)
                    for p in batch
                ],
            )

    def count(self, collection: str) -> int:
        return self.client.count(collection, exact=True).count
