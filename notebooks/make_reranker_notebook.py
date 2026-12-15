"""Write notebooks/kaggle_reranker_training.ipynb, embedding training/reranker/train_reranker.py
verbatim.

Run again after any change to train_reranker.py: a test fails if the notebook's copy differs.
    uv run python notebooks/make_reranker_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "training" / "reranker" / "train_reranker.py"
OUT = ROOT / "notebooks" / "kaggle_reranker_training.ipynb"
PACKAGES = (
    '"sentence-transformers==6.2.0" "transformers==5.20.2" "accelerate==1.15.0" '
    '"datasets==5.2.0" "mlflow==3.18.0"'
)


def md(text: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(True),
    }


def build() -> dict[str, object]:
    script = SCRIPT.read_text(encoding="utf-8")
    cells = [
        md("""
# MaintiDoc — fine-tuning du reranker sur Kaggle (V2, L2.4)

Ce notebook adapte `BAAI/bge-reranker-v2-m3` (révision figée) aux triplets de MaintiDoc, sur une GPU
T4 : fp16, attention SDPA, arrêt anticipé sur le nDCG@5 de validation, suivi MLflow. Le script
`training/reranker/train_reranker.py` est recopié tel quel ci-dessous.

**Préparation (une fois).**

1. Sur votre ordinateur : `make corpus` puis `make reranker-data`. Les fichiers sont dans
   `data/generated/reranker/` (`train.jsonl`, `val.jsonl`, `test.jsonl`, `stats.json`).
2. Kaggle → *Datasets* → *New dataset* : déposez ces quatre fichiers (jeu de données privé, par
   exemple `maintidoc-reranker-data`). Ce sont des données fictives.
3. Dans ce notebook : *Add input* → votre jeu de données ; *Accelerator = GPU T4 x2* ;
   *Internet = On* (téléchargement du modèle et des bibliothèques).

Puis *Run all*. Durée attendue : quelques minutes d'entraînement après le téléchargement du modèle.
"""),
        code(f"%pip install -q {PACKAGES}"),
        code("""
import torch

assert torch.cuda.is_available(), "Activez l'accélérateur GPU T4 dans les options de la session."
print(torch.cuda.get_device_name(0), torch.__version__)
"""),
        md("## Le script d'entraînement (copie de `training/reranker/train_reranker.py`)"),
        code("%%writefile train_reranker.py\n" + script),
        code("""
from pathlib import Path

found = sorted(Path("/kaggle/input").glob("**/train.jsonl"))
assert found, "Ajoutez le jeu de données des triplets (Add input)."
DATA = found[0].parent
print("Données :", DATA, sorted(p.name for p in DATA.iterdir()))
"""),
        code('!python train_reranker.py --data "$DATA" --out /kaggle/working/run'),
        code("""
import json
import shutil

results = json.loads(Path("/kaggle/working/run/results.json").read_text())
print(json.dumps({k: results[k] for k in ("val_per_epoch", "pool_metrics")}, indent=2))
shutil.rmtree("/kaggle/working/run/checkpoints", ignore_errors=True)  # only the best model is kept
archive = shutil.make_archive("/kaggle/working/maintidoc-reranker", "zip", "/kaggle/working/run")
print("À télécharger :", archive)
"""),
        md("""
## Ensuite, sur votre ordinateur

1. Téléchargez `maintidoc-reranker.zip` (panneau *Output*) et décompressez-le dans `models/`
   (le dossier `models/reranker-finetuned/` doit contenir `model.safetensors`). Ce dossier n'est pas
   versionné.
2. Copiez `results.json` dans `eval/reports/<date>-reranker-training/` : c'est la trace de
   l'entraînement (métriques sur les pools de candidats, par époque).
3. Suivez la procédure de comparaison (none / base / adapté) du livrable
   `docs/livrables/06_finetuning_v2.md`.

Les métriques de ce notebook portent sur les pools des triplets (passages or + négatifs difficiles),
pas sur la recherche complète : la comparaison qui compte (L2.5) est faite par
`make eval-reranker` sur la recherche complète, ensemble de test.
"""),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main() -> None:
    OUT.write_text(
        json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Écrit : {OUT}")


if __name__ == "__main__":
    main()
