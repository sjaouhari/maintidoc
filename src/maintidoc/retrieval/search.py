"""The single function allowed to read the vector index. It always applies the access filter.

Hard rule 2: `access_groups` must contain one of the user's groups for every node returned.
A security test fails if any other module calls a LlamaIndex read method (tests/security).

The filter is flat (two `ANY` conditions joined by AND) because the in-memory LlamaIndex store
used in tests refuses nested filters. PGVectorStore writes filter values into its SQL text, so
every value is re-validated against a strict pattern before any query (DECISIONS D-035).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from llama_index.core.schema import QueryBundle
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)

from maintidoc.schemas import EQUIPMENT_MODEL_PATTERN, GROUP_PATTERN, ElementType, User
from maintidoc.storage.vectors import ALL_MODELS, Kind, VectorIndex

_GROUP_RE = re.compile(GROUP_PATTERN)
_MODEL_RE = re.compile(EQUIPMENT_MODEL_PATTERN)
ELEMENT_TYPES: frozenset[str] = frozenset({"page", "paragraph", "table", "figure"})


class AccessDeniedError(Exception):
    """The user has no group: nothing may be searched."""


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float
    payload: dict[str, Any]  # node metadata + "text"


def access_filters(
    user: User,
    equipment_models: list[str] | None = None,
    element_types: list[ElementType] | None = None,
) -> MetadataFilters:
    """Groups filter (always), a model filter when the model is known, and optionally a filter
    on the element type (the tables tool).

    The model filter keeps documents that cover no model (general safety, lockout procedure):
    their `model_scope` is [ALL_MODELS].
    """
    if not user.groups:
        raise AccessDeniedError("utilisateur sans groupe d'accès")
    groups = list(user.groups)
    models_ = list(equipment_models or [])
    types: list[str] = list(element_types or [])
    if (
        not all(_GROUP_RE.fullmatch(g) for g in groups)
        or not all(_MODEL_RE.fullmatch(m) for m in models_)
        or not set(types) <= ELEMENT_TYPES
    ):
        raise ValueError("invalid group, model or element type in the access filter")
    filters: list[MetadataFilter | MetadataFilters] = [
        MetadataFilter(key="access_groups", operator=FilterOperator.ANY, value=groups)
    ]
    if models_:
        filters.append(
            MetadataFilter(
                key="model_scope", operator=FilterOperator.ANY, value=[*models_, ALL_MODELS]
            )
        )
    if types:
        filters.append(MetadataFilter(key="element_type", operator=FilterOperator.IN, value=types))
    return MetadataFilters(filters=filters, condition=FilterCondition.AND)


def search(
    index: VectorIndex,
    kind: Kind,
    vector: list[float],
    user: User,
    limit: int,
    models: list[str] | None = None,
    element_types: list[ElementType] | None = None,
) -> list[Hit]:
    retriever = index.index(kind).as_retriever(
        similarity_top_k=limit, filters=access_filters(user, models, element_types)
    )
    results = retriever.retrieve(QueryBundle(query_str="", embedding=vector))
    hits = [
        Hit(
            str(r.node.metadata["chunk_id"]),
            float(r.score or 0.0),
            {**r.node.metadata, "text": r.node.get_content()},
        )
        for r in results
    ]
    # Defense in depth: never return a node outside the user's groups, even if the filter changed.
    return [h for h in hits if set(h.payload.get("access_groups", [])) & set(user.groups)]
