"""Hard rule 2 (retrieval side): every search goes through one function that filters on groups.

The static test fails if any module other than `retrieval/search.py` calls a Qdrant method that
returns points or payloads, so the access filter cannot be bypassed by accident.
"""

import ast
from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models

from maintidoc.config import REPO_ROOT
from maintidoc.retrieval.search import AccessDeniedError, search
from maintidoc.schemas import User

SEARCH_MODULE = REPO_ROOT / "src" / "maintidoc" / "retrieval" / "search.py"
# Methods of qdrant-client 1.19.1 that return points, payloads or payload values (checked in its
# source; the older search / recommend / discover methods no longer exist).
READ_METHODS = {
    "query_points",
    "query_batch_points",
    "query_points_groups",
    "scroll",
    "facet",
    "retrieve",
}


def calls_to_read_methods(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        f"{path.name}:{node.lineno} {node.func.attr}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in READ_METHODS
    ]


def test_only_the_search_module_reads_the_index() -> None:
    offenders = []
    for path in sorted((REPO_ROOT / "src").rglob("*.py")) + sorted(
        (REPO_ROOT / "services").rglob("*.py")
    ):
        if path != SEARCH_MODULE:
            offenders += calls_to_read_methods(path)
    assert offenders == [], f"index read outside retrieval/search.py: {offenders}"
    assert calls_to_read_methods(SEARCH_MODULE), "the search module must be the one that reads"


@pytest.fixture()
def index() -> QdrantClient:
    """Three points: pumps, compressors, and electrical schematic (restricted)."""
    client = QdrantClient(":memory:")
    client.create_collection(
        "text_chunks", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
    )
    points = [
        ("pompes", ["maint_pompes"], ["PC-200"]),
        ("compresseurs", ["maint_compresseurs"], ["CV-55"]),
        ("schema", ["habilitation_electrique"], ["PC-200"]),
        ("securite", ["maint_pompes", "maint_compresseurs", "habilitation_electrique"], []),
    ]
    client.upsert(
        "text_chunks",
        points=[
            models.PointStruct(
                id=i,
                vector=[1.0, 0.1 * i],
                payload={"chunk_id": name, "access_groups": groups, "equipment_models": eq},
            )
            for i, (name, groups, eq) in enumerate(points)
        ],
    )
    return client


def user(*groups: str) -> User:
    return User(user_id="u", display_name="Test", role="technicien", groups=list(groups))


def ids(hits: list) -> set[str]:  # type: ignore[type-arg]
    return {h.chunk_id for h in hits}


def test_results_are_limited_to_the_user_groups(index: QdrantClient) -> None:
    assert ids(search(index, "text_chunks", [1, 0], user("maint_pompes"), 10)) == {
        "pompes",
        "securite",
    }
    assert ids(search(index, "text_chunks", [1, 0], user("maint_compresseurs"), 10)) == {
        "compresseurs",
        "securite",
    }
    everything = user("maint_pompes", "maint_compresseurs", "habilitation_electrique")
    assert ids(search(index, "text_chunks", [1, 0], everything, 10)) == {
        "pompes",
        "compresseurs",
        "schema",
        "securite",
    }


def test_model_filter_keeps_general_documents(index: QdrantClient) -> None:
    hits = search(
        index,
        "text_chunks",
        [1, 0],
        user("maint_pompes", "habilitation_electrique"),
        10,
        models=["PC-200"],
    )
    assert ids(hits) == {"pompes", "schema", "securite"}


def test_user_without_groups_cannot_search(index: QdrantClient) -> None:
    with pytest.raises(AccessDeniedError):
        search(index, "text_chunks", [1, 0], user(), 10)
