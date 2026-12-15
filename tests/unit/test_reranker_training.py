"""V2 reranker data (L2.3) and the Kaggle training notebook (L2.4)."""

import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from maintidoc.config import REPO_ROOT
from maintidoc.corpus.catalog import MODEL_SPLITS
from maintidoc.retrieval.rerank import WeightsMismatchError, check_local_weights
from maintidoc.text import contains_value
from maintidoc.training.reranker_data import SOURCES, build_dataset, stratified_sample

SCRIPT = REPO_ROOT / "training" / "reranker" / "train_reranker.py"
NOTEBOOK = REPO_ROOT / "notebooks" / "kaggle_reranker_training.ipynb"


@pytest.fixture(scope="module")
def dataset(corpus: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("reranker")
    stats = build_dataset(corpus, out / "data", out / "verification_log.csv")
    triples = {
        split: [
            json.loads(line) for line in (out / "data" / f"{split}.jsonl").open(encoding="utf-8")
        ]
        for split in ("train", "val", "test")
    }
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    return {
        "stats": stats,
        "triples": triples,
        "log": out / "verification_log.csv",
        "values": {f["fact_id"]: f["value"] for f in manifest["facts"]},
    }


def model_of(chunk_id: str) -> str:
    # Each document is about one model: its id ends with the model code (depannage_pc200).
    code = chunk_id.split("@")[0].split("_")[-1].upper()
    return f"{code[:2]}-{code[2:]}"


def test_train_has_the_expected_size_and_all_four_sources(dataset: dict[str, Any]) -> None:
    train = dataset["stats"]["splits"]["train"]
    assert 800 <= train["triples"] <= 1500
    assert set(train["by_source"]) == set(SOURCES)


def test_negatives_never_contain_the_expected_value(dataset: dict[str, Any]) -> None:
    for triples in dataset["triples"].values():
        for t in triples:
            value = dataset["values"][t["query_id"]]
            assert t["negative_id"] != t["positive_id"]
            if value:
                assert not contains_value(t["negative"], value), t["triple_id"]


def test_every_passage_stays_in_its_split(dataset: dict[str, Any]) -> None:
    for split, triples in dataset["triples"].items():
        for t in triples:
            for chunk in (t["positive_id"], t["negative_id"]):
                assert MODEL_SPLITS[model_of(chunk)] == split, t["triple_id"]


def test_questions_are_worded_differently_in_each_split(dataset: dict[str, Any]) -> None:
    """With the model names masked, no train question is a val or test question."""

    def masked(split: str) -> set[str]:
        return {
            re.sub(r"\b(la|le|du|de la|ma|mon) (PC|CV)-\d+", "<modèle>", t["query"])
            for t in dataset["triples"][split]
        }

    assert not masked("train") & masked("val")
    assert not masked("train") & masked("test")


def test_the_verification_log_holds_100_stratified_rows_to_check(dataset: dict[str, Any]) -> None:
    with dataset["log"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 100
    assert {r["split"] for r in rows} == {"train", "val", "test"}
    assert {r["source"] for r in rows} == set(SOURCES)
    assert all(r["auto_check"] == "ok" and r["verdict"] == "" for r in rows)


def test_the_sample_is_deterministic(dataset: dict[str, Any]) -> None:
    from maintidoc.training.reranker_data import Triple

    everything = [Triple(**t) for ts in dataset["triples"].values() for t in ts]
    assert stratified_sample(everything, 100, 7) == stratified_sample(everything, 100, 7)


# --- The training script (loaded from its file: it is not part of the package) ---------------


def training_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("train_reranker", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRIPLES = [
    {"query_id": "q1", "query": "Q1", "positive_id": "p1", "positive": "P1",
     "negative_id": "n1", "negative": "N1"},
    {"query_id": "q1", "query": "Q1", "positive_id": "p1", "positive": "P1",
     "negative_id": "n2", "negative": "N2"},
    {"query_id": "q2", "query": "Q2", "positive_id": "p2", "positive": "P2",
     "negative_id": "n1", "negative": "N1"},
]  # fmt: skip


def test_training_pairs_keep_each_positive_once() -> None:
    pairs = training_module().training_pairs(TRIPLES)
    assert pairs == [
        ("Q1", "P1", 1.0),
        ("Q1", "N1", 0.0),
        ("Q1", "N2", 0.0),
        ("Q2", "P2", 1.0),
        ("Q2", "N1", 0.0),
    ]


def test_rerank_pools_group_by_question() -> None:
    pools = training_module().rerank_pools(TRIPLES)
    assert pools == [
        {"query": "Q1", "positive": ["P1"], "negative": ["N1", "N2"]},
        {"query": "Q2", "positive": ["P2"], "negative": ["N1"]},
    ]


def test_mlflow_metric_names_have_no_at_sign() -> None:
    assert training_module().mlflow_name("val_ndcg@5") == "val_ndcg_at_5"


def test_the_fine_tuned_weights_must_match_the_pinned_digest(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"poids")
    digest = hashlib.sha256(b"poids").hexdigest()
    check_local_weights(tmp_path, digest[:12])
    with pytest.raises(WeightsMismatchError):
        check_local_weights(tmp_path, "0123456789ab")


def test_the_notebook_embeds_the_current_script_and_pins_its_libraries() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    embedded = next(c for c in cells if c.startswith("%%writefile train_reranker.py\n"))
    copy = embedded.removeprefix("%%writefile train_reranker.py\n").rstrip("\n")
    assert copy == SCRIPT.read_text(encoding="utf-8").rstrip("\n"), (
        "run: uv run python notebooks/make_reranker_notebook.py"
    )
    install = next(c for c in cells if c.startswith("%pip install"))
    assert "sentence-transformers==6.2.0" in install and "mlflow==3.18.0" in install
