"""Multimodal retrieval: three candidate lists, Reciprocal Rank Fusion, rerank, threshold.

1. Candidates (top 20 each, always through the access-filtered `search`):
   BGE-M3 dense on `text_chunks`, CLIP text -> image and, with a photo, CLIP image -> image on
   `visual_elements` (LlamaIndex indexes over PGVector); hard filter on the model when the
   nameplate gave it.
2. Reciprocal Rank Fusion (k = 60), top 30.
3. Rerank; drop what scores under the threshold calibrated on the validation split.
4. A superseded element is kept only if no element of the current version of the same document
   ranks above it, and it is flagged.
5. Keep 6 text elements and up to 2 images (figures or pages). Nothing left: insufficient evidence.

`collect()` and `rerank()` are separate so the evaluation can run them in two passes and never
hold the embedders and the reranker in memory at the same time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from PIL import Image

from maintidoc.config import RetrievalSettings
from maintidoc.ingestion.embedders import ImageEmbedder, TextEmbedder
from maintidoc.retrieval.fusion import reciprocal_rank_fusion
from maintidoc.retrieval.query import build_query
from maintidoc.retrieval.rerank import Reranker
from maintidoc.retrieval.search import Hit, search
from maintidoc.schemas import Chunk, ElementRef, ElementType, Indicator, User
from maintidoc.storage.vectors import VectorIndex

TEXT_TYPES = ("paragraph", "table")
VISUAL_TYPES = ("figure", "page")


@dataclass(frozen=True)
class EvidenceQuery:
    question: str
    user: User
    equipment_model: str | None = None
    indicators: Sequence[Indicator] = ()
    photo: Image.Image | None = None


@dataclass(frozen=True)
class Candidate:
    chunk_id: str
    payload: dict[str, Any]
    rrf_score: float
    rerank_score: float | None = None

    @property
    def is_visual(self) -> bool:
        return bool(self.payload["element_type"] in VISUAL_TYPES)

    @property
    def superseded(self) -> bool:
        return bool(self.payload["doc_status"] == "superseded")

    def passage(self) -> str:
        """What the reranker reads: document title + element text (caption and OCR for figures)."""
        return f"{self.payload.get('document_title', '')}\n{self.payload.get('text', '')}"

    def to_chunk(self) -> Chunk:
        p = self.payload
        ref = ElementRef(
            document_id=p["document_id"],
            document_version=p["document_version"],
            page=p["page"],
            element_id=p["element_id"],
        )
        return Chunk(
            chunk_id=p["chunk_id"],
            ref=ref,
            title=p["title"],
            element_type=p["element_type"],
            equipment_family=p["equipment_family"],
            equipment_models=p["equipment_models"],
            access_groups=p["access_groups"],
            doc_status=p["doc_status"],
            text=p["text"],
            image_key=p.get("image_key"),
            source=p["source"],
        )


@dataclass(frozen=True)
class Evidence:
    query_text: str
    texts: list[Candidate]
    visuals: list[Candidate]
    ranked: list[Candidate] = field(default_factory=list)  # the full reranked list (evaluation)

    @property
    def insufficient(self) -> bool:
        return not self.texts and not self.visuals

    @property
    def used_superseded(self) -> bool:
        return any(c.superseded for c in self.texts + self.visuals)


class Retriever:
    def __init__(
        self,
        index: VectorIndex,
        text_embedder: TextEmbedder | None,
        image_embedder: ImageEmbedder | None,
        reranker: Reranker | None,
        settings: RetrievalSettings,
    ) -> None:
        self.index, self.settings = index, settings
        self.text_embedder, self.image_embedder, self.reranker = (
            text_embedder,
            image_embedder,
            reranker,
        )

    def _embedders(self) -> tuple[TextEmbedder, ImageEmbedder]:
        if self.text_embedder is None or self.image_embedder is None:
            raise RuntimeError("searching needs the embedders")
        return self.text_embedder, self.image_embedder

    def text_hits(
        self,
        query_text: str,
        user: User,
        models: list[str] | None,
        element_types: list[ElementType] | None = None,
    ) -> list[Hit]:
        """BGE-M3 dense search on the text passages (optionally tables only)."""
        text_embedder, _ = self._embedders()
        vector = text_embedder.embed_texts([query_text])[0]
        k = self.settings.candidates_per_retriever
        return search(self.index, "text", vector, user, k, models, element_types)

    def figure_hits(self, query_text: str, user: User, models: list[str] | None) -> list[Hit]:
        """CLIP text -> image search on the figures and pages."""
        _, image_embedder = self._embedders()
        vector = image_embedder.embed_texts([query_text])[0]
        k = self.settings.candidates_per_retriever
        return search(self.index, "visual", vector, user, k, models)

    def photo_hits(self, photo: Image.Image, user: User, models: list[str] | None) -> list[Hit]:
        """CLIP image -> image search: the technician's photo against the figures and pages."""
        _, image_embedder = self._embedders()
        vector = image_embedder.embed_images([photo])[0]
        k = self.settings.candidates_per_retriever
        return search(self.index, "visual", vector, user, k, models)

    def fuse(self, lists: list[list[Hit]]) -> list[Candidate]:
        """Step 2: Reciprocal Rank Fusion of the candidate lists, top 30."""
        payloads = {hit.chunk_id: hit.payload for hits in lists for hit in hits}
        fused = reciprocal_rank_fusion(
            [[h.chunk_id for h in hits] for hits in lists], self.settings.rrf_k
        )
        return [
            Candidate(cid, payloads[cid], score)
            for cid, score in fused[: self.settings.fused_top_k]
        ]

    def collect(self, query: EvidenceQuery) -> tuple[str, list[Candidate]]:
        """Steps 1 and 2 with the fixed list of searches (evaluation, and the agent's fallback)."""
        query_text = build_query(query.question, query.equipment_model, query.indicators)
        models = [query.equipment_model] if query.equipment_model else None
        lists = [
            self.text_hits(query_text, query.user, models),
            self.figure_hits(query_text, query.user, models),
        ]
        if query.photo is not None:
            lists.append(self.photo_hits(query.photo, query.user, models))
        return query_text, self.fuse(lists)

    def rerank(self, query_text: str, candidates: list[Candidate]) -> list[Candidate]:
        """Step 3 (ordering only): with no reranker, the fusion order is kept."""
        scores = (
            None
            if self.reranker is None
            else self.reranker.score(query_text, [c.passage() for c in candidates])
        )
        if scores is None:
            return candidates
        scored = [replace(c, rerank_score=s) for c, s in zip(candidates, scores, strict=True)]
        return sorted(scored, key=lambda c: (-(c.rerank_score or 0.0), -c.rrf_score, c.chunk_id))

    def select(self, query_text: str, ranked: list[Candidate]) -> Evidence:
        """Steps 3 (threshold), 4 and 5."""
        threshold = self.reranker.threshold if self.reranker is not None else None
        kept = [
            c
            for c in ranked
            if threshold is None or c.rerank_score is None or c.rerank_score >= threshold
        ]
        current_seen: set[str] = set()
        filtered = []
        for candidate in kept:
            document_id = candidate.payload["document_id"]
            if candidate.superseded and document_id in current_seen:
                continue  # the current version of this document is more relevant
            if not candidate.superseded:
                current_seen.add(document_id)
            filtered.append(candidate)
        texts = [c for c in filtered if not c.is_visual][: self.settings.keep_text]
        visuals = [c for c in filtered if c.is_visual][: self.settings.keep_figures]
        return Evidence(query_text, texts, visuals, ranked)

    def find_evidence(self, query: EvidenceQuery) -> Evidence:
        query_text, candidates = self.collect(query)
        return self.select(query_text, self.rerank(query_text, candidates))
