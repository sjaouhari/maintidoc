"""Hard rule 2 (retrieval side): every search goes through one function that filters on groups.

The static test fails if any module other than `retrieval/search.py` calls a LlamaIndex method
that reads nodes from an index or a vector store, so the access filter cannot be bypassed.
"""

import ast
from pathlib import Path

import pytest
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

from maintidoc.config import REPO_ROOT
from maintidoc.ingestion.embedders import FakeImageEmbedder, FakeTextEmbedder, llama_embed_models
from maintidoc.retrieval.search import AccessDeniedError, access_filters, search
from maintidoc.schemas import User
from maintidoc.storage.vectors import ALL_MODELS, VectorIndex

SEARCH_MODULE = REPO_ROOT / "src" / "maintidoc" / "retrieval" / "search.py"
# LlamaIndex methods that return nodes or their content (llama-index-core 0.14.25): retrievers,
# query engines, vector-store queries and node listings.
READ_METHODS = {
    "as_retriever",
    "as_query_engine",
    "as_chat_engine",
    "retrieve",
    "aretrieve",
    "query",
    "aquery",
    "get_nodes",
    "aget_nodes",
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
    sources = sorted((REPO_ROOT / "src").rglob("*.py")) + sorted(
        (REPO_ROOT / "services").rglob("*.py")
    )
    for path in sources:
        if path != SEARCH_MODULE:
            offenders += calls_to_read_methods(path)
    assert offenders == [], f"index read outside retrieval/search.py: {offenders}"
    assert calls_to_read_methods(SEARCH_MODULE), "the search module must be the one that reads"


def node(name: str, groups: list[str], scope: list[str], vector: list[float]) -> TextNode:
    return TextNode(
        id_=name,
        text=f"texte {name}",
        embedding=vector,
        metadata={
            "chunk_id": name,
            "access_groups": groups,
            "model_scope": scope,
            "element_type": "paragraph",
        },
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=name)},
    )


@pytest.fixture()
def index() -> VectorIndex:
    """Four nodes: pumps, compressors, electrical schematic (restricted), general safety."""
    vectors = VectorIndex.memory(llama_embed_models(FakeTextEmbedder(2), FakeImageEmbedder(2)))
    vectors.add(
        "text",
        [
            node("pompes", ["maint_pompes"], ["PC-200"], [1.0, 0.0]),
            node("compresseurs", ["maint_compresseurs"], ["CV-55"], [1.0, 0.1]),
            node("schema", ["habilitation_electrique"], ["PC-200"], [1.0, 0.2]),
            node(
                "securite",
                ["maint_pompes", "maint_compresseurs", "habilitation_electrique"],
                [ALL_MODELS],
                [1.0, 0.3],
            ),
        ],
    )
    return vectors


def user(*groups: str) -> User:
    return User(user_id="u", display_name="Test", role="technicien", groups=list(groups))


def ids(index: VectorIndex, u: User, models: list[str] | None = None) -> set[str]:
    return {h.chunk_id for h in search(index, "text", [1.0, 0.0], u, 10, models)}


def test_results_are_limited_to_the_user_groups(index: VectorIndex) -> None:
    assert ids(index, user("maint_pompes")) == {"pompes", "securite"}
    assert ids(index, user("maint_compresseurs")) == {"compresseurs", "securite"}
    everything = user("maint_pompes", "maint_compresseurs", "habilitation_electrique")
    assert ids(index, everything) == {"pompes", "compresseurs", "schema", "securite"}


def test_model_filter_keeps_general_documents(index: VectorIndex) -> None:
    assert ids(index, user("maint_pompes", "habilitation_electrique"), ["PC-200"]) == {
        "pompes",
        "schema",
        "securite",
    }
    assert ids(index, user("maint_pompes"), ["PC-750"]) == {"securite"}


def test_user_without_groups_cannot_search(index: VectorIndex) -> None:
    with pytest.raises(AccessDeniedError):
        search(index, "text", [1.0, 0.0], user(), 10)


@pytest.mark.parametrize(
    ("groups", "models"),
    [
        (["maint_pompes' OR '1'='1"], None),  # PGVectorStore writes filter values into its SQL
        (["maint_pompes"], ["PC-200'] OR true --"]),
        (["Maint Pompes"], None),
    ],
)
def test_filter_values_are_validated_before_any_query(
    groups: list[str], models: list[str] | None
) -> None:
    hostile = User.model_construct(user_id="u", display_name="x", role="technicien", groups=groups)
    with pytest.raises(ValueError, match="invalid group, model or element type"):
        access_filters(hostile, models)


def test_element_type_values_are_validated_before_any_query() -> None:
    pumps = user("maint_pompes")
    with pytest.raises(ValueError, match="invalid group, model or element type"):
        access_filters(pumps, None, ["table') OR true --"])  # type: ignore[list-item]


def test_element_type_filter_keeps_the_group_filter(index: VectorIndex) -> None:
    pumps = user("maint_pompes")
    hits = search(index, "text", [1.0, 0.0], pumps, 10, element_types=["paragraph"])
    assert hits and all(set(h.payload["access_groups"]) & {"maint_pompes"} for h in hits)
    assert not search(index, "text", [1.0, 0.0], pumps, 10, element_types=["table"])
