"""P4: fusion, query building, rerankers and retrieval metrics."""

import math

import pytest

from maintidoc.evaluation.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from maintidoc.retrieval.fusion import reciprocal_rank_fusion
from maintidoc.retrieval.query import build_query
from maintidoc.retrieval.rerank import LexicalReranker
from maintidoc.schemas import Indicator


def test_rrf_rewards_items_found_by_several_retrievers() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"], ["b"]], k=60)
    assert fused[0][0] == "b"
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61 + 1 / 61)
    assert [item for item, _ in fused] == ["b", "a", "d", "c"]


def test_rrf_ties_are_broken_deterministically() -> None:
    assert [i for i, _ in reciprocal_rank_fusion([["x"], ["y"]])] == ["x", "y"]


def test_query_includes_model_and_lit_indicators() -> None:
    indicators = [
        Indicator(label="TEMP", color="orange", state="allumé"),
        Indicator(label="DÉFAUT", color="rouge", state="éteint"),
    ]
    query = build_query("Que signifie ce voyant ?", "PC-200", indicators)
    assert "PC-200" in query and "TEMP orange allumé" in query and "DÉFAUT" not in query
    assert build_query("Question ?", None, []) == "Question ?"


def test_lexical_reranker_prefers_overlapping_passages() -> None:
    scores = LexicalReranker().score(
        "voyant TEMP orange PC-200", ["Alarme voyant TEMP orange", "Vidange huile"]
    )
    assert scores[0] > scores[1] and all(0.0 <= s <= 1.0 for s in scores)


def test_retrieval_metrics_with_graded_relevance() -> None:
    relevance = {"exact": 2, "same_page": 1}
    ranking = ["x", "same_page", "exact", "y"]
    assert recall_at_k(ranking, {"exact"}, 5) == 1.0
    assert recall_at_k(ranking, {"exact"}, 2) == 0.0
    assert mrr_at_k(ranking, {"exact"}, 10) == pytest.approx(1 / 3)
    ideal = 2 / math.log2(2) + 1 / math.log2(3)
    actual = 1 / math.log2(3) + 2 / math.log2(4)
    assert ndcg_at_k(ranking, relevance, 5) == pytest.approx(actual / ideal)
    assert ndcg_at_k(["exact", "same_page"], relevance, 5) == pytest.approx(1.0)
    assert ndcg_at_k(["y"], relevance, 5) == 0.0
