"""Retrieval evaluation: Recall@5, nDCG@5, MRR@10 per reranker, and a threshold suggestion.

Two conditions: with the model filter (nameplate readable) and without it. Two passes: first the
candidates with the embedders loaded, then each reranker on its own, so the models never all
sit in memory together (7 GB available to Docker on the development laptop).
Reports go to eval/reports/<timestamp>-retrieval-<split>/ (JSON + Markdown).
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

from maintidoc.auth.users import DEMO_USERS
from maintidoc.config import REPO_ROOT, Settings, get_settings
from maintidoc.evaluation.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from maintidoc.evaluation.retrieval_queries import RetrievalQuery, build_queries
from maintidoc.ingestion.embedders import (
    IMAGE_DIM,
    TEXT_DIM,
    ImageEmbedder,
    TextEmbedder,
    llama_embed_models,
    make_embedders,
)
from maintidoc.retrieval.rerank import make_reranker
from maintidoc.retrieval.retriever import Candidate, EvidenceQuery, Retriever
from maintidoc.storage.metadata import postgres_params
from maintidoc.storage.vectors import VectorIndex

CONDITIONS = ("with_model_filter", "no_model_filter")


@dataclass(frozen=True)
class QueryRun:
    query: RetrievalQuery
    condition: str
    query_text: str
    candidates: list[Candidate]


def collect_candidates(
    settings: Settings,
    index: VectorIndex,
    text_embedder: TextEmbedder,
    image_embedder: ImageEmbedder,
    queries: list[RetrievalQuery],
) -> list[QueryRun]:
    retriever = Retriever(index, text_embedder, image_embedder, None, settings.retrieval)
    runs = []
    for query in queries:
        for condition in CONDITIONS:
            model = query.model if condition == "with_model_filter" else None
            q = EvidenceQuery(query.question, DEMO_USERS[query.user_id], equipment_model=model)
            query_text, candidates = retriever.collect(q)
            runs.append(QueryRun(query, condition, query_text, candidates))
    text_embedder.release()  # the rerankers are loaded only after this
    image_embedder.release()
    return runs


def suggest_threshold(positive: list[float], negative: list[float]) -> dict[str, Any]:
    """Threshold on the top-1 score maximizing balanced accuracy (answer vs. abstain)."""
    if not positive or not negative:
        return {"threshold": None, "reason": "pas assez d'exemples"}
    values = sorted(set(positive + negative))
    candidates = [(a + b) / 2 for a, b in pairwise(values)] or values
    best = max(
        candidates,
        key=lambda t: (
            (
                sum(p >= t for p in positive) / len(positive)
                + sum(n < t for n in negative) / len(negative)
            )
            / 2
        ),
    )
    return {
        "threshold": round(best, 4),
        "kept_answerable": round(sum(p >= best for p in positive) / len(positive), 3),
        "rejected_unanswerable": round(sum(n < best for n in negative) / len(negative), 3),
        "positive_top1_median": round(statistics.median(positive), 4),
        "negative_top1_median": round(statistics.median(negative), 4),
    }


def evaluate(runs: list[QueryRun], retriever: Retriever) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    positive: list[float] = []
    negative: list[float] = []
    for run in runs:
        ranked = retriever.rerank(run.query_text, run.candidates)
        ids = [c.chunk_id for c in ranked]
        top_score = (
            ranked[0].rerank_score if ranked and ranked[0].rerank_score is not None else None
        )
        if not run.query.answerable:
            if top_score is not None and run.condition == "no_model_filter":
                negative.append(top_score)
            rows.append(
                {
                    "query_id": run.query.query_id,
                    "condition": run.condition,
                    "kind": "unanswerable",
                    "top1": ids[:1],
                    "top1_score": top_score,
                }
            )
            continue
        gold = set(run.query.gold)
        if top_score is not None and ids[0] in gold:
            positive.append(top_score)
        rows.append(
            {
                "query_id": run.query.query_id,
                "condition": run.condition,
                "kind": run.query.kind,
                "question": run.query.question,
                "recall@5": recall_at_k(ids, gold, 5),
                "ndcg@5": round(ndcg_at_k(ids, run.query.relevance, 5), 4),
                "mrr@10": round(mrr_at_k(ids, gold, 10), 4),
                "top5": ids[:5],
                "gold": sorted(gold),
            }
        )
    summary = {}
    for condition in CONDITIONS:
        scored = [r for r in rows if r["condition"] == condition and r["kind"] != "unanswerable"]
        summary[condition] = {
            "queries": len(scored),
            "recall@5": round(statistics.mean(r["recall@5"] for r in scored), 4),
            "ndcg@5": round(statistics.mean(r["ndcg@5"] for r in scored), 4),
            "mrr@10": round(statistics.mean(r["mrr@10"] for r in scored), 4),
            "by_kind": {
                kind: round(statistics.mean(r["ndcg@5"] for r in scored if r["kind"] == kind), 4)
                for kind in sorted({r["kind"] for r in scored})
            },
        }
    return {"summary": summary, "threshold": suggest_threshold(positive, negative), "rows": rows}


def worst_queries(rows: list[dict[str, Any]], n: int = 10) -> list[dict[str, Any]]:
    scored = [
        r for r in rows if r["kind"] != "unanswerable" and r["condition"] == "no_model_filter"
    ]
    return sorted(scored, key=lambda r: (r["ndcg@5"], r["mrr@10"]))[:n]


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        f"# Évaluation de la recherche — ensemble {report['split']}",
        "",
        f"Index `{report['versions']['index_version']}`, "
        f"corpus `{report['versions']['corpus_version']}`, "
        f"encodeur texte `{report['versions']['text_embedder']}`.",
        "",
        "| Reranker | Condition | Requêtes | Recall@5 | nDCG@5 | MRR@10 |",
        "|---|---|---|---|---|---|",
    ]
    for name, result in report["rerankers"].items():
        for condition, s in result["summary"].items():
            cells = [name, condition, s["queries"], s["recall@5"], s["ndcg@5"], s["mrr@10"]]
            lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    for name, result in report["rerankers"].items():
        lines += [
            "",
            f"## Seuil suggéré ({name})",
            "",
            "```",
            json.dumps(result["threshold"], ensure_ascii=False),
            "```",
            "",
            f"## Les 10 requêtes les moins bien servies ({name}, sans filtre de modèle)",
            "",
        ]
        for row in result["worst"]:
            scores = f"nDCG@5 {row['ndcg@5']}, MRR@10 {row['mrr@10']}"
            lines.append(f"- `{row['query_id']}` — {scores} : {row['question']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Évalue la recherche (Recall@5, nDCG@5, MRR@10).")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument(
        "--rerankers", nargs="+", choices=["none", "base", "finetuned"], default=["none", "base"]
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    manifest = json.loads(
        (REPO_ROOT / settings.corpus.output_dir / "manifest.json").read_text(encoding="utf-8")
    )
    index_manifest = json.loads(
        (REPO_ROOT / "data" / "index" / "index_manifest.json").read_text(encoding="utf-8")
    )
    text_embedder, image_embedder = make_embedders(settings)
    index = VectorIndex.postgres(
        postgres_params(settings),
        llama_embed_models(text_embedder, image_embedder),
        {"text": TEXT_DIM, "visual": IMAGE_DIM},
    )
    queries = build_queries(manifest, args.split)

    runs = collect_candidates(settings, index, text_embedder, image_embedder, queries)
    gc.collect()  # the embedders are released before the rerankers are loaded

    report: dict[str, Any] = {
        "split": args.split,
        "versions": {
            "index_version": index_manifest["index_version"],
            "corpus_version": index_manifest["corpus_version"],
            "text_embedder": index_manifest["embedders"]["text"],
            "image_embedder": index_manifest["embedders"]["image"],
        },
        "retrieval_settings": settings.retrieval.model_dump(),
        "queries": {
            "answerable": sum(q.answerable for q in queries),
            "unanswerable": sum(not q.answerable for q in queries),
        },
        "rerankers": {},
    }
    for name in args.rerankers:
        variant = settings.model_copy(
            update={"retrieval": settings.retrieval.model_copy(update={"reranker": name})}
        )
        reranker = make_reranker(variant)
        result = evaluate(runs, Retriever(index, None, None, reranker, settings.retrieval))
        result["reranker_version"] = reranker.name
        result["worst"] = worst_queries(result["rows"])
        report["rerankers"][name] = result
        del reranker
        gc.collect()

    out = REPO_ROOT / "eval" / "reports" / f"{datetime.now():%Y%m%d-%H%M%S}-retrieval-{args.split}"
    out.mkdir(parents=True)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    write_markdown(out / "report.md", report)
    for name, result in report["rerankers"].items():
        print(name, json.dumps(result["summary"], ensure_ascii=False))
    print(f"Rapport : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
