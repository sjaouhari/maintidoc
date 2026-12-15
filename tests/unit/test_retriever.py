"""P4: the retriever end to end on a small in-memory index (fake embedders, lexical reranker)."""

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from maintidoc.auth.users import DEMO_USERS
from maintidoc.config import RetrievalSettings, load_settings
from maintidoc.evaluation.retrieval_queries import TEMPLATES, build_queries
from maintidoc.ingestion.embedders import FakeImageEmbedder, FakeTextEmbedder, llama_embed_models
from maintidoc.ingestion.extract import ExtractionSettings
from maintidoc.ingestion.ocr import NoOcr
from maintidoc.ingestion.pipeline import Models, Stores, ingest_corpus
from maintidoc.retrieval.rerank import LexicalReranker, NoReranker
from maintidoc.retrieval.retriever import Candidate, EvidenceQuery, Retriever
from maintidoc.storage.metadata import MemoryMetadataStore
from maintidoc.storage.objects import MemoryObjectStore
from maintidoc.storage.vectors import VectorIndex

BASE = load_settings(environ={}).retrieval


def empty_index() -> VectorIndex:
    return VectorIndex.memory(llama_embed_models(FakeTextEmbedder(), FakeImageEmbedder()))


@pytest.fixture()
def client(small_corpus: Path) -> VectorIndex:
    vectors = empty_index()
    stores = Stores(MemoryObjectStore(), MemoryMetadataStore(), vectors)
    models = Models(FakeTextEmbedder(), FakeImageEmbedder(), NoOcr())
    ingest_corpus(
        small_corpus, ExtractionSettings(), 1, models, stores, small_corpus / "index_manifest.json"
    )
    return vectors


def retriever(
    client: VectorIndex, settings: RetrievalSettings = BASE, threshold: float | None = None
) -> Retriever:
    reranker = LexicalReranker(threshold)
    return Retriever(client, FakeTextEmbedder(), FakeImageEmbedder(), reranker, settings)


def test_pump_question_finds_the_pump_guide(client: VectorIndex) -> None:
    query = EvidenceQuery(
        "Que signifie le voyant TEMP orange allumé ?", DEMO_USERS["tech.pompes"], "PC-200"
    )
    evidence = retriever(client).find_evidence(query)
    assert not evidence.insufficient
    assert evidence.texts[0].payload["document_id"] == "depannage_pc200"
    assert len(evidence.texts) <= BASE.keep_text and len(evidence.visuals) <= BASE.keep_figures
    assert all(not c.is_visual for c in evidence.texts) and all(
        c.is_visual for c in evidence.visuals
    )


def test_results_respect_the_user_groups(client: VectorIndex) -> None:
    query = EvidenceQuery("voyant TEMP orange disjoncteur schéma", DEMO_USERS["tech.compresseurs"])
    evidence = retriever(client).find_evidence(query)
    for candidate in evidence.ranked:
        assert "maint_compresseurs" in candidate.payload["access_groups"]
    # In this small index the compressor user only has the superseded CV-75 guide: flagged fallback.
    assert evidence.used_superseded


def test_high_threshold_means_insufficient_evidence(client: VectorIndex) -> None:
    query = EvidenceQuery(
        "Que signifie le voyant TEMP orange ?", DEMO_USERS["tech.pompes"], "PC-200"
    )
    assert retriever(client, threshold=1.01).find_evidence(query).insufficient


def test_each_reranker_gets_its_own_calibrated_threshold() -> None:
    assert BASE.rerank_thresholds == {"base": 0.5547}  # eval/reports/20261031-111004-retrieval-val


def test_photo_adds_an_image_search(client: VectorIndex) -> None:
    photo = Image.new("RGB", (320, 240), (200, 200, 200))
    with_photo = EvidenceQuery("voyant TEMP", DEMO_USERS["tech.pompes"], "PC-200", photo=photo)
    _, candidates = retriever(client).collect(with_photo)
    assert any(c.is_visual for c in candidates)


def test_no_reranker_keeps_the_fusion_order(client: VectorIndex) -> None:
    r = Retriever(client, FakeTextEmbedder(), FakeImageEmbedder(), NoReranker(), BASE)
    query_text, candidates = r.collect(EvidenceQuery("alarme A01", DEMO_USERS["tech.pompes"]))
    assert r.rerank(query_text, candidates) == candidates


def candidate(
    chunk_id: str, document_id: str, status: str, score: float, kind: str = "paragraph"
) -> Candidate:
    payload: dict[str, Any] = {
        "document_id": document_id,
        "doc_status": status,
        "element_type": kind,
    }
    return Candidate(chunk_id, payload, rrf_score=0.01, rerank_score=score)


def test_superseded_element_is_dropped_when_the_current_version_ranks_higher() -> None:
    ranked = [
        candidate("v2", "depannage_cv75", "current", 0.9),
        candidate("v1", "depannage_cv75", "superseded", 0.8),
    ]
    evidence = Retriever(empty_index(), None, None, None, BASE).select("q", ranked)
    assert [c.chunk_id for c in evidence.texts] == ["v2"] and not evidence.used_superseded


def test_superseded_element_is_kept_and_flagged_when_it_ranks_first() -> None:
    ranked = [
        candidate("v1", "depannage_cv75", "superseded", 0.9),
        candidate("v2", "depannage_cv75", "current", 0.4),
    ]
    evidence = Retriever(empty_index(), None, None, None, BASE).select("q", ranked)
    assert [c.chunk_id for c in evidence.texts] == ["v1", "v2"] and evidence.used_superseded


def test_queries_per_split_use_their_own_wording(manifest: dict[str, Any]) -> None:
    val = build_queries(manifest, "val")
    answerable = [q for q in val if q.answerable]
    assert {q.model for q in answerable} == {"PC-500", "CV-110"}
    assert any(not q.answerable for q in val)
    for q in answerable:
        assert all(score in (1, 2) for score in q.relevance.values())
        assert {g for g, s in q.relevance.items() if s == 2} == set(q.gold)
    for kind, by_split in TEMPLATES.items():
        assert len(set(by_split.values())) == 3, kind  # train, val and test wordings all differ
    assert {q.user_id for q in answerable if q.kind == "electrical"} == {"resp.maintenance"}
