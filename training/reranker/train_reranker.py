"""Fine-tune BAAI/bge-reranker-v2-m3 on the MaintiDoc triples (V2, L2.4). Runs on a Kaggle T4.

    python train_reranker.py --data <dir with train/val/test.jsonl> --out <output dir>

- Pairs: each triple gives (question, negative, 0); each (question, positive) is kept once with 1.
  Loss: binary cross-entropy, so scores stay in [0, 1] like the base model (the abstention
  threshold is calibrated again on val afterwards).
- T4: fp16 (no bf16), SDPA attention, gradient checkpointing, batch 8 x 2 accumulation steps.
- Early stopping on val nDCG@5 (each val question reranks its gold passages and its negatives),
  best epoch kept. The test pools are scored once at the end, for the base and the adapted model.
- MLflow: parameters, val metrics per epoch and final metrics in a local SQLite store
  (mlflow.db + mlartifacts/), downloaded with the model.
- results.json: everything needed to report the run, with the base model revision and the
  SHA-256 of the data files.

This file is copied verbatim into notebooks/kaggle_reranker_training.ipynb (a test checks it).
It does not import MaintiDoc: the Kaggle session only has this file and the data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

BASE_MODEL = "BAAI/bge-reranker-v2-m3"
BASE_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"  # configs/settings.yaml
SEED = 1234
METRIC = "val_ndcg@5"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def training_pairs(triples: list[dict[str, Any]]) -> list[tuple[str, str, float]]:
    """(question, passage, label): every negative once, every distinct positive once."""
    pairs: list[tuple[str, str, float]] = []
    seen_positive: set[tuple[str, str]] = set()
    for t in triples:
        key = (t["query_id"], t["positive_id"])
        if key not in seen_positive:
            seen_positive.add(key)
            pairs.append((t["query"], t["positive"], 1.0))
        pairs.append((t["query"], t["negative"], 0.0))
    return pairs


def rerank_pools(triples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One pool per question: its gold passages (positive) and its hard negatives."""
    pools: dict[str, dict[str, Any]] = {}
    for t in triples:
        pool = pools.setdefault(
            t["query_id"], {"query": t["query"], "positive": {}, "negative": {}}
        )
        pool["positive"][t["positive_id"]] = t["positive"]
        pool["negative"][t["negative_id"]] = t["negative"]
    return [
        {
            "query": p["query"],
            "positive": list(p["positive"].values()),
            "negative": list(p["negative"].values()),
        }
        for _, p in sorted(pools.items())
    ]


def mlflow_name(metric: str) -> str:
    """MLflow refuses "@" in metric names: ndcg@5 -> ndcg_at_5."""
    return metric.replace("@", "_at_")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(model: Any, pools: list[dict[str, Any]], name: str) -> dict[str, float]:
    from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator

    evaluator = CrossEncoderRerankingEvaluator(
        pools, at_k=5, name=name, batch_size=16, write_csv=False
    )
    return {k: float(v) for k, v in evaluator(model).items()}


def train(
    data: Path,
    out: Path,
    epochs: int,
    learning_rate: float,
    base_model: str = BASE_MODEL,
    base_revision: str = BASE_REVISION,
) -> dict[str, Any]:
    import mlflow
    import torch
    from datasets import Dataset
    from sentence_transformers.cross_encoder import (
        CrossEncoder,
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
    from transformers import EarlyStoppingCallback

    splits = {s: read_jsonl(data / f"{s}.jsonl") for s in ("train", "val", "test")}
    pairs = training_pairs(splits["train"])
    val_pools, test_pools = rerank_pools(splits["val"]), rerank_pools(splits["test"])
    fp16 = torch.cuda.is_available()  # T4: fp16, never bf16

    model = CrossEncoder(
        base_model,
        revision=base_revision,
        max_length=384,
        model_kwargs={"attn_implementation": "sdpa"},
    )
    base_val = evaluate(model, val_pools, "val")
    base_test = evaluate(model, test_pools, "test")

    args = CrossEncoderTrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        warmup_steps=0.1,  # a float is a ratio of the training steps (Transformers 5)
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        gradient_checkpointing=True,
        fp16=fp16,
        bf16=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model=f"eval_{METRIC}",
        greater_is_better=True,
        logging_steps=10,
        report_to="none",
        seed=SEED,
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict(
            {
                "query": [p[0] for p in pairs],
                "passage": [p[1] for p in pairs],
                "label": [p[2] for p in pairs],
            }
        ),
        loss=BinaryCrossEntropyLoss(model),
        evaluator=CrossEncoderRerankingEvaluator(
            val_pools, at_k=5, name="val", batch_size=16, write_csv=False
        ),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )
    trainer.train()
    per_epoch = [
        {"epoch": e["epoch"], METRIC: e[f"eval_{METRIC}"]}
        for e in trainer.state.log_history
        if f"eval_{METRIC}" in e
    ]
    adapted_val = evaluate(model, val_pools, "val")  # the best epoch, reloaded at the end
    adapted_test = evaluate(model, test_pools, "test")
    model.save_pretrained(str(out / "reranker-finetuned"))
    weights = sha256_of(out / "reranker-finetuned" / "model.safetensors")

    results = {
        "base_model": base_model,
        "base_revision": base_revision,
        "seed": SEED,
        "epochs_max": epochs,
        "learning_rate": learning_rate,
        "fp16": fp16,
        "train_pairs": len(pairs),
        "train_triples": len(splits["train"]),
        "data_sha256": {s: sha256_of(data / f"{s}.jsonl") for s in splits},
        # The pinned "revision" of the adapted model in configs/settings.yaml: first 12 characters.
        "weights_sha256": weights,
        "val_per_epoch": per_epoch,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "pool_metrics": {
            "base": {**base_val, **base_test},
            "adapted": {**adapted_val, **adapted_test},
        },
        "note": "Métriques sur les pools de candidats des triplets (or + négatifs difficiles), "
        "pas sur la recherche complète : la comparaison L2.5 se fait sur la recherche complète.",
    }
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # MLflow 3: SQLite store (the file store is deprecated), artifacts next to it.
    mlflow.set_tracking_uri(f"sqlite:///{(out / 'mlflow.db').resolve()}")
    if mlflow.get_experiment_by_name("maintidoc-reranker") is None:
        mlflow.create_experiment(
            "maintidoc-reranker", artifact_location=(out / "mlartifacts").resolve().as_uri()
        )
    mlflow.set_experiment("maintidoc-reranker")
    with mlflow.start_run(run_name="bge-reranker-v2-m3-maintidoc"):
        mlflow.log_params(
            {k: results[k] for k in ("base_model", "base_revision", "seed", "learning_rate")}
            | {"epochs_max": epochs, "train_pairs": len(pairs), "fp16": fp16}
            | {"weights_sha256": weights[:12]}
        )
        for row in per_epoch:
            mlflow.log_metric(mlflow_name(METRIC), row[METRIC], step=round(row["epoch"]))
        for which, metrics in results["pool_metrics"].items():
            mlflow.log_metrics({mlflow_name(f"{which}_{k}"): v for k, v in metrics.items()})
        mlflow.log_artifact(str(out / "results.json"))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the MaintiDoc reranker")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    # Only to check the code path quickly with a tiny model; the real run keeps the defaults.
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--base-revision", default=BASE_REVISION)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = train(args.data, args.out, args.epochs, args.lr, args.base_model, args.base_revision)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
