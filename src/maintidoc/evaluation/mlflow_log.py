"""Logs evaluation reports (eval/reports/<run>/report.json) to a local MLflow store.

`make mlflow-log`: runs with `uv run --with mlflow==3.18.0`, because MLflow is not a dependency of
the application. The report files in eval/reports/ stay the reference; MLflow indexes them to
compare runs (store eval/mlflow.db, gitignored). A run already logged (same name) is skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from maintidoc.config import REPO_ROOT

EXPERIMENT = "maintidoc-evaluation"
STORE = REPO_ROOT / "eval" / "mlflow.db"


def flat_metrics(tree: Any, prefix: str = "") -> dict[str, float]:
    """Numbers of a nested report, with dotted names: {"a": {"b": 1}} -> {"a.b": 1.0}.
    Booleans and missing values (not measured) are left out; MLflow refuses "@" in names, so
    ndcg@5 becomes ndcg_at_5."""
    metrics: dict[str, float] = {}
    if isinstance(tree, dict):
        for key, value in tree.items():
            name = str(key).replace("@", "_at_")
            metrics.update(flat_metrics(value, f"{prefix}{name}."))
    elif isinstance(tree, int | float) and not isinstance(tree, bool):
        metrics[prefix.rstrip(".")] = float(tree)
    return metrics


def metrics_of(report: dict[str, Any]) -> dict[str, float]:
    """The summary of a scenarios report, or the reranker metrics of a retrieval report."""
    if "summary" in report:
        return flat_metrics(report["summary"])
    return flat_metrics(report.get("rerankers", {}))


def params_of(report: dict[str, Any]) -> dict[str, str]:
    return {k: str(v) for k, v in flat_params(report.get("versions", {})).items()}


def flat_params(tree: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    params: dict[str, Any] = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            params.update(flat_params(value, f"{prefix}{key}."))
        else:
            params[f"{prefix}{key}"] = value
    return params


def log_report(folder: Path) -> bool:
    import mlflow

    if mlflow.search_runs(
        experiment_names=[EXPERIMENT], filter_string=f"tags.mlflow.runName = '{folder.name}'"
    ).shape[0]:
        return False
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    with mlflow.start_run(run_name=folder.name):
        mlflow.log_params(params_of(report))
        mlflow.log_metrics(metrics_of(report))
        for name in ("report.md", "report.json", "resources.json"):
            if (folder / name).is_file():
                mlflow.log_artifact(str(folder / name))
    return True


def main(argv: list[str] | None = None) -> int:
    import mlflow

    parser = argparse.ArgumentParser(
        description="Enregistre les rapports d'évaluation dans MLflow."
    )
    parser.add_argument("reports", nargs="*", type=Path, help="dossiers (défaut : tous)")
    args = parser.parse_args(argv)
    folders = args.reports or sorted(
        p.parent for p in (REPO_ROOT / "eval" / "reports").glob("*/report.json")
    )
    mlflow.set_tracking_uri(f"sqlite:///{STORE.as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(
            EXPERIMENT, artifact_location=(REPO_ROOT / "eval" / "mlartifacts").as_uri()
        )
    mlflow.set_experiment(EXPERIMENT)
    for folder in folders:
        print(f"{folder.name} : {'enregistré' if log_report(folder) else 'déjà présent'}")
    print(
        "Consulter : uv run --with mlflow==3.18.0 mlflow ui --backend-store-uri "
        f"sqlite:///{STORE.as_posix()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
