"""The single function allowed to read the vector index. It always applies the access filter.

Hard rule 2: `access_groups` must intersect the user's groups for every point returned. A
security test fails if any other module calls a Qdrant read method (tests/security).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient, models

from maintidoc.schemas import User


class AccessDeniedError(Exception):
    """The user has no group: nothing may be searched."""


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float
    payload: dict[str, Any]


def access_filter(user: User, equipment_models: list[str] | None = None) -> models.Filter:
    """Groups filter (always) and, when the nameplate gave the model, a model filter.

    The model filter keeps documents that cover no model (general safety, lockout procedure).
    """
    if not user.groups:
        raise AccessDeniedError("utilisateur sans groupe d'accès")
    must: list[Any] = [
        models.FieldCondition(key="access_groups", match=models.MatchAny(any=list(user.groups)))
    ]
    if equipment_models:
        must.append(
            models.Filter(
                should=[
                    models.FieldCondition(
                        key="equipment_models", match=models.MatchAny(any=equipment_models)
                    ),
                    models.IsEmptyCondition(is_empty=models.PayloadField(key="equipment_models")),
                ]
            )
        )
    return models.Filter(must=must)


def search(
    client: QdrantClient,
    collection: str,
    vector: list[float],
    user: User,
    limit: int,
    models: list[str] | None = None,
) -> list[Hit]:
    response = client.query_points(
        collection,
        query=vector,
        query_filter=access_filter(user, models),
        limit=limit,
        with_payload=True,
    )
    hits = [
        Hit(str((p.payload or {})["chunk_id"]), float(p.score), dict(p.payload or {}))
        for p in response.points
    ]
    # Defense in depth: never return a point outside the user's groups, even if the filter changed.
    return [h for h in hits if set(h.payload.get("access_groups", [])) & set(user.groups)]
