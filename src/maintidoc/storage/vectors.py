"""Vector index with LlamaIndex: collections `text_chunks` (BGE-M3), `visual_elements` (CLIP).

Each collection is a LlamaIndex `VectorStoreIndex` over a vector store: PGVector in the stack,
LlamaIndex's in-memory `SimpleVectorStore` in unit tests (same filters, see DECISIONS D-035).
This module writes. Reading goes only through `retrieval/search.py`, which always applies the
access filter (a security test fails on any other read path).

LlamaIndex quirk: when a node is stored, the `document_id` key of the *filter* metadata is
overwritten with the node's `ref_doc_id` (`document@version` here); the node returned by a search
keeps our original metadata. So no filter uses `document_id`; deletion goes through `ref_doc_id`.
"""

from __future__ import annotations

import uuid
from typing import Any, Literal

import psycopg
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import BaseNode, ImageNode, NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.core.vector_stores import SimpleVectorStore
from llama_index.core.vector_stores.types import BasePydanticVectorStore
from psycopg import sql

from maintidoc.schemas import Chunk

Kind = Literal["text", "visual"]
TEXT_COLLECTION = "text_chunks"
VISUAL_COLLECTION = "visual_elements"
ALL_MODELS = "ALL_MODELS"  # model_scope of documents that cover no model (safety, lockout)
# Metadata indexed in PostgreSQL: GIN on the arrays used by the access filter.
IndexedType = Literal["text", "text[]"]
INDEXED_KEYS: set[tuple[str, IndexedType]] = {
    ("access_groups", "text[]"),
    ("model_scope", "text[]"),
    ("doc_status", "text"),
}
HNSW = {
    "hnsw_m": 16,
    "hnsw_ef_construction": 64,
    "hnsw_ef_search": 40,
    "hnsw_dist_method": "vector_cosine_ops",
}


def point_id(chunk_id: str) -> str:
    """Stable node id: indexing the same element twice replaces it (idempotent ingestion)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"maintidoc:{chunk_id}"))


def ref_doc_id(document_id: str, version: str) -> str:
    return f"{document_id}@{version}"


def chunk_metadata(chunk: Chunk, document_title: str) -> dict[str, Any]:
    """Everything a search result needs to cite, display and re-check access."""
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.ref.document_id,
        "document_version": chunk.ref.document_version,
        "page": chunk.ref.page,
        "element_id": chunk.ref.element_id,
        "element_type": chunk.element_type,
        "title": chunk.title,
        "document_title": document_title,
        "equipment_family": chunk.equipment_family,
        "equipment_models": chunk.equipment_models,
        "model_scope": chunk.equipment_models or [ALL_MODELS],
        "access_groups": chunk.access_groups,
        "doc_status": chunk.doc_status,
        "image_key": chunk.image_key,
        "source": chunk.source,
    }


def make_node(chunk: Chunk, document_title: str, embedding: list[float], kind: Kind) -> BaseNode:
    """A LlamaIndex node with its precomputed embedding: text node, or image node for pages and
    figures."""
    common: dict[str, Any] = {
        "id_": point_id(chunk.chunk_id),
        "text": chunk.text,
        "metadata": chunk_metadata(chunk, document_title),
        "embedding": embedding,
        "relationships": {
            NodeRelationship.SOURCE: RelatedNodeInfo(
                node_id=ref_doc_id(chunk.ref.document_id, chunk.ref.document_version)
            )
        },
    }
    if kind == "visual":
        # The image itself stays in MinIO: the node only points to it.
        return ImageNode(image_path=chunk.image_key, image_mimetype="image/png", **common)
    return TextNode(**common)


class VectorIndex:
    def __init__(
        self,
        stores: dict[Kind, BasePydanticVectorStore],
        embed_models: dict[Kind, BaseEmbedding],
        conninfo: str | None = None,
        tables: dict[Kind, str] | None = None,
        schema: str = "public",
    ) -> None:
        self._stores, self._embed_models = stores, embed_models
        self._conninfo, self._tables, self._schema = conninfo, tables or {}, schema
        self._indexes = {kind: self._open(kind) for kind in stores}

    def _open(self, kind: Kind) -> VectorStoreIndex:
        context = StorageContext.from_defaults(vector_store=self._stores[kind])
        return VectorStoreIndex(
            nodes=[], storage_context=context, embed_model=self._embed_models[kind]
        )

    @classmethod
    def memory(cls, embed_models: dict[Kind, BaseEmbedding]) -> VectorIndex:
        return cls({"text": SimpleVectorStore(), "visual": SimpleVectorStore()}, embed_models)

    @classmethod
    def postgres(
        cls,
        conninfo_params: dict[str, Any],
        embed_models: dict[Kind, BaseEmbedding],
        dims: dict[Kind, int],
        prefix: str = "",
        schema: str = "public",
    ) -> VectorIndex:
        from llama_index.vector_stores.postgres import PGVectorStore

        tables: dict[Kind, str] = {
            "text": prefix + TEXT_COLLECTION,
            "visual": prefix + VISUAL_COLLECTION,
        }
        stores: dict[Kind, BasePydanticVectorStore] = {
            kind: PGVectorStore.from_params(
                host=conninfo_params["host"],
                port=str(conninfo_params["port"]),
                database=conninfo_params["dbname"],
                user=conninfo_params["user"],
                password=conninfo_params["password"],
                table_name=tables[kind],
                schema_name=schema,
                embed_dim=dims[kind],
                use_jsonb=True,
                hnsw_kwargs=dict(HNSW),
                indexed_metadata_keys=set(INDEXED_KEYS),
            )
            for kind in ("text", "visual")
        }
        conninfo = psycopg.conninfo.make_conninfo(**conninfo_params)
        return cls(stores, embed_models, conninfo, tables, schema)

    def index(self, kind: Kind) -> VectorStoreIndex:
        """For retrieval/search.py only: the access-filtered read path."""
        return self._indexes[kind]

    def add(self, kind: Kind, nodes: list[BaseNode]) -> None:
        if nodes:
            self._indexes[kind].insert_nodes(nodes)

    def delete_document(self, document_id: str, version: str) -> None:
        for index in self._indexes.values():
            index.delete_ref_doc(ref_doc_id(document_id, version), delete_from_docstore=True)

    def count(self, kind: Kind) -> int:
        store = self._stores[kind]
        if isinstance(store, SimpleVectorStore):
            return len(store.data.embedding_dict)
        if self._conninfo is None:
            raise RuntimeError("no connection to count PGVector rows")
        name = f"data_{self._tables[kind]}"  # PGVectorStore naming
        with psycopg.connect(self._conninfo) as conn:
            exists = conn.execute("SELECT to_regclass(%s)", (f"{self._schema}.{name}",)).fetchone()
            if exists is None or exists[0] is None:
                return 0  # nothing indexed yet: PGVectorStore creates the table on first use
            table = sql.Identifier(self._schema, name)
            row = conn.execute(sql.SQL("SELECT count(*) FROM {}").format(table)).fetchone()
        return int(row[0]) if row else 0

    def clear(self) -> None:
        """Remove every vector (configuration change: embedders or extraction rules).

        The fake and real embedders have the same dimensions, so emptying the tables is enough.
        """
        for kind, store in self._stores.items():
            if isinstance(store, SimpleVectorStore):
                self._stores[kind] = SimpleVectorStore()
            else:
                store.clear()
        self._indexes = {kind: self._open(kind) for kind in self._stores}
