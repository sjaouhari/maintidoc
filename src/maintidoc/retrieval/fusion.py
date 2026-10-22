"""Reciprocal Rank Fusion: merge ranked lists from different retrievers without comparing scores."""

from __future__ import annotations


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """score(item) = sum over the lists of 1 / (k + rank).

    Ties keep a fixed (alphabetical) order, so results are reproducible.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
