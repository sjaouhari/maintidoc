"""Rerankers, switchable in the settings: none | base | finetuned (+ a lexical fake for tests)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

from maintidoc.config import REPO_ROOT, ModelRef, Settings
from maintidoc.text import normalize_for_match

_WORD_RE = re.compile(r"\w+")
WEIGHTS_FILE = "model.safetensors"


class Reranker(Protocol):
    name: str
    threshold: float | None  # passages scoring under it are dropped (calibrated on val)

    def score(self, query: str, passages: list[str]) -> list[float] | None:
        """One relevance score in [0, 1] per passage, or None to keep the fusion order."""
        ...


class NoReranker:
    name = "none"
    threshold: float | None = None

    def score(self, query: str, passages: list[str]) -> list[float] | None:
        return None


class LexicalReranker:
    """Share of the query's words found in the passage. Stands in for the model in tests."""

    name = "lexical-fake"

    def __init__(self, threshold: float | None = None) -> None:
        self.threshold = threshold

    def score(self, query: str, passages: list[str]) -> list[float] | None:
        words = set(_WORD_RE.findall(normalize_for_match(query)))
        if not words:
            return [0.0] * len(passages)
        return [
            len(words & set(_WORD_RE.findall(normalize_for_match(p)))) / len(words)
            for p in passages
        ]


class WeightsMismatchError(ValueError):
    """The local model's weights are not the ones pinned in the settings."""


def check_local_weights(folder: Path, revision: str) -> None:
    """A fine-tuned model is a local folder pinned by the SHA-256 of its weights (its revision
    is the start of that digest): another file under the same name is refused."""
    digest = hashlib.sha256((folder / WEIGHTS_FILE).read_bytes()).hexdigest()
    if not digest.startswith(revision):
        raise WeightsMismatchError(
            f"{folder.name}: SHA-256 {digest[:12]} does not match the pinned revision {revision}"
        )


class CrossEncoderReranker:
    def __init__(
        self,
        ref: ModelRef,
        threshold: float | None = None,
        max_length: int = 512,
        batch_size: int = 8,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.threshold = threshold

        folder = REPO_ROOT / ref.id
        if folder.is_dir():  # the fine-tuned copy, e.g. models/reranker-finetuned
            check_local_weights(folder, ref.revision)
            self._model = CrossEncoder(str(folder), max_length=max_length, device="cpu")
        else:
            self._model = CrossEncoder(
                ref.id, revision=ref.revision, max_length=max_length, device="cpu"
            )
        self.name, self.batch_size = f"{ref.id}@{ref.revision}", batch_size

    def score(self, query: str, passages: list[str]) -> list[float] | None:
        if not passages:
            return []
        scores = self._model.predict([(query, p) for p in passages], batch_size=self.batch_size)
        return [float(s) for s in scores]  # sigmoid output of bge-reranker: in [0, 1]


def make_reranker(settings: Settings) -> Reranker:
    choice = settings.retrieval.reranker
    if choice == "none":
        return NoReranker()
    if settings.embedder == "fake":  # tests and CI: no model download, no calibrated threshold
        return LexicalReranker()
    ref = settings.models.reranker_base if choice == "base" else settings.models.reranker_finetuned
    if ref is None:  # excluded by the settings validator, kept for the type checker
        raise ValueError("no fine-tuned reranker configured")
    return CrossEncoderReranker(ref, settings.retrieval.rerank_thresholds.get(choice))
