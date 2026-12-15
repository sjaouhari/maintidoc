"""Training data of the reranker (V2, L2.3): (question, positive passage, hard negative) triples.

The questions are the retrieval queries of each split (`evaluation.retrieval_queries`): the train
wording is never the val or test wording. Passages are the elements extracted from the generated
PDFs, in the exact form the reranker reads at inference: document title + element text.

Four sources of hard negatives (two each per question, the most similar first):

    same_document  another element of the gold document (another page)
    same_model     an element of another document of the same model (incl. a superseded version)
    other_model    the gold element of the same fact for another model of the split: same text,
                   other value (e.g. TEMP orange = 80 °C on PC-200, 85 °C on PC-350)
    lexical        the most similar remaining element of the split (word overlap)

Every triple is verified automatically (D-011): the negative is not a gold element nor on a gold
page, never contains the expected value, and comes from a document of the same split (no leak from
test to train; transverse documents, tied to no model, are left out). A stratified sample of 100
triples goes to `verification_log.csv` for the human check.

Run: `uv run python -m maintidoc.training.reranker_data` (after `make corpus`).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from maintidoc.config import REPO_ROOT
from maintidoc.corpus.catalog import MODEL_SPLITS
from maintidoc.evaluation.retrieval_queries import RetrievalQuery, build_queries, chunk_id
from maintidoc.ingestion.extract import ExtractionSettings, extract_document
from maintidoc.ingestion.ocr import NoOcr
from maintidoc.retrieval.rerank import LexicalReranker
from maintidoc.text import contains_value

SPLITS = ("train", "val", "test")
SOURCES = ("same_document", "same_model", "other_model", "lexical")
PER_SOURCE = 2
SAMPLE_SIZE = 100
EXCERPT_CHARS = 220
DEFAULT_CORPUS = REPO_ROOT / "data" / "generated"
DEFAULT_OUT = DEFAULT_CORPUS / "reranker"
VERIFICATION_LOG = REPO_ROOT / "training" / "reranker" / "verification_log.csv"


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    document_id: str
    model: str
    page: int
    text: str  # document title + element text, as the reranker reads it


@dataclass(frozen=True)
class Triple:
    triple_id: str
    split: str
    query_id: str
    kind: str
    query: str
    positive_id: str
    positive: str
    negative_id: str
    negative: str
    source: str


def load_passages(corpus_dir: Path) -> list[Passage]:
    """Text elements of the documents tied to exactly one model (pages excluded)."""
    index = yaml.safe_load((corpus_dir / "docs_index.yaml").read_text(encoding="utf-8"))
    settings = ExtractionSettings(render_images=False)
    passages = []
    for doc in index["documents"]:
        if len(doc["models"]) != 1:  # transverse documents belong to no split
            continue
        for element in extract_document(corpus_dir / doc["file"], settings, NoOcr()):
            if element.element_type == "page" or not element.text.strip():
                continue
            passages.append(
                Passage(
                    chunk_id(doc["document_id"], doc["version"], element.element_id),
                    doc["document_id"],
                    doc["models"][0],
                    element.page,
                    f"{doc['title']}\n{element.text}",
                )
            )
    return passages


def sibling_fact_ids(fact_id: str, split: str, family_of: dict[str, str]) -> list[str]:
    """The same fact for the other models of the split, same family first."""
    parts = fact_id.split("/")
    model = parts[1]
    others = [m for m, s in MODEL_SPLITS.items() if s == split and m != model]
    others.sort(key=lambda m: (family_of[m] != family_of[model], m))
    return ["/".join([parts[0], other, *parts[2:]]) for other in others]


class TripleBuilder:
    def __init__(self, manifest: dict[str, Any], passages: list[Passage]) -> None:
        self.facts = {f["fact_id"]: f for f in manifest["facts"]}
        self.passages = {p.chunk_id: p for p in passages}
        self.family_of = {f["model"]: f["family"] for f in manifest["facts"] if f["model"]}
        self.scorer = LexicalReranker()
        self.rejected: Counter[str] = Counter()

    def _ranked(self, query: str, candidates: list[Passage]) -> list[Passage]:
        scores = self.scorer.score(query, [p.text for p in candidates]) or []
        order = sorted(zip(scores, candidates, strict=True), key=lambda x: (-x[0], x[1].chunk_id))
        return [p for _, p in order]

    def _valid(self, query: RetrievalQuery, passage: Passage, taken: set[str]) -> bool:
        """The automatic verification of a negative."""
        if passage.chunk_id in query.relevance or passage.chunk_id in taken:
            return False
        if MODEL_SPLITS[passage.model] != query.split:
            self.rejected["other_split"] += 1
            return False
        value = self.facts[query.query_id]["value"]
        if value and contains_value(passage.text, value):
            self.rejected["contains_gold_value"] += 1
            return False
        return True

    def _candidates(self, query: RetrievalQuery, source: str) -> list[Passage]:
        gold_docs = {self.passages[g].document_id for g in query.gold if g in self.passages}
        in_split = [p for p in self.passages.values() if MODEL_SPLITS[p.model] == query.split]
        if source == "same_document":
            return [p for p in in_split if p.document_id in gold_docs]
        if source == "same_model":
            return [
                p for p in in_split if p.model == query.model and p.document_id not in gold_docs
            ]
        if source == "other_model":
            siblings = sibling_fact_ids(query.query_id, query.split, self.family_of)
            for fact_id in siblings:
                fact = self.facts.get(fact_id)
                if fact is None:
                    continue
                ids = [
                    chunk_id(loc["document_id"], loc["document_version"], loc["element_id"])
                    for loc in fact["locations"]
                    if loc["doc_status"] == "current"
                ]
                found = [self.passages[i] for i in ids if i in self.passages]
                if found:
                    return found
            return [p for p in in_split if p.model != query.model]
        return in_split

    def negatives(self, query: RetrievalQuery) -> list[tuple[str, Passage]]:
        taken: set[str] = set()
        chosen: list[tuple[str, Passage]] = []
        for source in SOURCES:
            candidates = self._candidates(query, source)
            ranked = (
                candidates if source == "other_model" else self._ranked(query.question, candidates)
            )
            picked = 0
            for passage in ranked:
                if picked == PER_SOURCE:
                    break
                if self._valid(query, passage, taken):
                    taken.add(passage.chunk_id)
                    chosen.append((source, passage))
                    picked += 1
        return chosen

    def triples(self, query: RetrievalQuery) -> list[Triple]:
        positives = [self.passages[g] for g in query.gold if g in self.passages]
        if not positives:
            self.rejected["no_positive_passage"] += 1
            return []
        result = []
        for number, (source, negative) in enumerate(self.negatives(query)):
            positive = positives[number % len(positives)]
            result.append(
                Triple(
                    f"{query.query_id}#{number}",
                    query.split,
                    query.query_id,
                    query.kind,
                    query.question,
                    positive.chunk_id,
                    positive.text,
                    negative.chunk_id,
                    negative.text,
                    source,
                )
            )
        return result


def stratified_sample(triples: list[Triple], size: int, seed: int) -> list[Triple]:
    """`size` triples spread over split x source in proportion to their counts."""
    groups: dict[tuple[str, str], list[Triple]] = defaultdict(list)
    for triple in triples:
        groups[(triple.split, triple.source)].append(triple)
    rng = random.Random(seed)
    sample: list[Triple] = []
    for key in sorted(groups):
        group = groups[key]
        quota = max(1, round(size * len(group) / len(triples)))
        sample += rng.sample(group, min(quota, len(group)))
    rng.shuffle(sample)
    return sorted(sample[:size], key=lambda t: t.triple_id)


def excerpt(text: str) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= EXCERPT_CHARS else one_line[: EXCERPT_CHARS - 1] + "…"


def write_verification_log(sample: list[Triple], path: Path) -> None:
    """Human check: `verdict` (ok / ko) and `comment` are filled by hand."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["triple_id", "split", "source", "query", "positive_id", "positive_excerpt",
             "negative_id", "negative_excerpt", "auto_check", "verdict", "comment"]
        )  # fmt: skip
        for t in sample:
            writer.writerow(
                [t.triple_id, t.split, t.source, t.query, t.positive_id, excerpt(t.positive),
                 t.negative_id, excerpt(t.negative), "ok", "", ""]
            )  # fmt: skip


def build_dataset(
    corpus_dir: Path, out_dir: Path, log_path: Path, seed: int = 1234
) -> dict[str, Any]:
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    builder = TripleBuilder(manifest, load_passages(corpus_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    everything: list[Triple] = []
    stats: dict[str, Any] = {"corpus_version": manifest["corpus_version"], "splits": {}}
    for split in SPLITS:
        queries = [q for q in build_queries(manifest, split) if q.answerable]
        triples = [t for q in queries for t in builder.triples(q)]
        everything += triples
        with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for triple in triples:
                handle.write(json.dumps(asdict(triple), ensure_ascii=False) + "\n")
        stats["splits"][split] = {
            "queries": len(queries),
            "triples": len(triples),
            "by_source": dict(Counter(t.source for t in triples)),
            "models": sorted({m for m, s in MODEL_SPLITS.items() if s == split}),
        }
    stats["rejected_candidates"] = dict(builder.rejected)
    stats["total_triples"] = len(everything)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_verification_log(stratified_sample(everything, SAMPLE_SIZE, seed), log_path)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--log", type=Path, default=VERIFICATION_LOG)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.corpus, args.out, args.log), indent=2))


if __name__ == "__main__":
    main()
