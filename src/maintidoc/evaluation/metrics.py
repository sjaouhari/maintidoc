"""Retrieval metrics: Recall@k, MRR@k and graded nDCG@k (exact element = 2, same page = 1)."""

from __future__ import annotations

import math


def recall_at_k(ranking: list[str], relevant: set[str], k: int) -> float:
    """Share of the relevant elements found in the first k results."""
    if not relevant:
        return 0.0
    return len(relevant & set(ranking[:k])) / len(relevant)


def mrr_at_k(ranking: list[str], relevant: set[str], k: int) -> float:
    """1 / rank of the first relevant result within the first k, else 0."""
    for rank, item in enumerate(ranking[:k], start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranking: list[str], relevance: dict[str, int], k: int) -> float:
    """Graded nDCG: DCG = sum of rel / log2(rank + 1), divided by the best possible DCG."""
    dcg = sum(
        relevance.get(item, 0) / math.log2(rank + 1)
        for rank, item in enumerate(ranking[:k], start=1)
    )
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0
