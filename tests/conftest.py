"""Shared fixtures: the synthetic corpus is generated once per test session (~20 s)."""

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from maintidoc.agent.prompts import PromptRegistry
from maintidoc.agent.service import Assistant
from maintidoc.api.app import Services
from maintidoc.api.quotas import RequestQuota
from maintidoc.auth.users import DEMO_USERS
from maintidoc.config import REPO_ROOT, load_settings
from maintidoc.corpus.catalog import Catalog, load_catalog
from maintidoc.corpus.generate import generate_corpus
from maintidoc.ingestion.embedders import FakeImageEmbedder, FakeTextEmbedder, llama_embed_models
from maintidoc.ingestion.extract import ExtractionSettings
from maintidoc.ingestion.ocr import NoOcr
from maintidoc.ingestion.pipeline import Models, Stores, ingest_corpus
from maintidoc.retrieval.rerank import LexicalReranker
from maintidoc.retrieval.retriever import Retriever
from maintidoc.storage.metadata import MemoryMetadataStore
from maintidoc.storage.objects import MemoryObjectStore
from maintidoc.storage.vectors import VectorIndex
from maintidoc.vlm.mock import MockBackend

CATALOG_DIR = REPO_ROOT / "data" / "catalog"
SEED = 1234


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    return load_catalog(CATALOG_DIR)


@pytest.fixture(scope="session")
def corpus_seed() -> int:
    return SEED


@pytest.fixture(scope="session")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("corpus")
    generate_corpus(CATALOG_DIR, out, SEED)
    return out


@pytest.fixture(scope="session")
def docs_index(corpus: Path) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = yaml.safe_load(
        (corpus / "docs_index.yaml").read_text(encoding="utf-8")
    )["documents"]
    return docs


@pytest.fixture(scope="session")
def manifest(corpus: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    return data


# Four documents covering the interesting cases: a troubleshooting guide, a restricted
# electrical schematic, the scanned sheet (OCR) and the superseded version.
SMALL_SUBSET = [
    ("depannage_pc200", "2.1"),
    ("schema_elec_cv55", "1.0"),
    ("fiche_intervention_scan", "1.0"),
    ("depannage_cv75", "1.0"),
]


@pytest.fixture(scope="session")
def small_subset() -> list[tuple[str, str]]:
    return SMALL_SUBSET


def copy_small_corpus(corpus: Path, dest: Path) -> Path:
    """Copy the four SMALL_SUBSET documents of the corpus, with their own docs_index.yaml."""
    index = yaml.safe_load((corpus / "docs_index.yaml").read_text(encoding="utf-8"))
    index["documents"] = [
        d for d in index["documents"] if (d["document_id"], d["version"]) in SMALL_SUBSET
    ]
    (dest / "pdfs").mkdir(parents=True)
    for doc in index["documents"]:
        shutil.copy(corpus / doc["file"], dest / doc["file"])
    (dest / "docs_index.yaml").write_text(
        yaml.safe_dump(index, allow_unicode=True), encoding="utf-8"
    )
    return dest


@pytest.fixture()
def small_corpus(corpus: Path, tmp_path: Path) -> Path:
    """A copy of four documents of the session corpus, with their own docs_index.yaml."""
    return copy_small_corpus(corpus, tmp_path)


def index_small_corpus(corpus: Path, dest: Path) -> Stores:
    """The four documents indexed in memory stores (fake embedders, no OCR)."""
    small = copy_small_corpus(corpus, dest)
    stores = Stores(
        MemoryObjectStore(),
        MemoryMetadataStore(),
        VectorIndex.memory(llama_embed_models(FakeTextEmbedder(), FakeImageEmbedder())),
    )
    models = Models(FakeTextEmbedder(), FakeImageEmbedder(), NoOcr())
    ingest_corpus(small, ExtractionSettings(), 1, models, stores, small / "index_manifest.json")
    return stores


@pytest.fixture(scope="session")
def small_stores(corpus: Path, tmp_path_factory: pytest.TempPathFactory) -> Stores:
    """The small corpus indexed once for the session: read-only tests only."""
    return index_small_corpus(corpus, tmp_path_factory.mktemp("small_stores"))


TEST_JWT_SECRET = "jwt-secret-for-tests-only-0123456789abcdef"
TEST_PASSWORD = "mot-de-passe-de-test"


def make_services(stores: Stores, upload_dir: Path) -> Services:
    """API services over in-memory stores: mock VLM, fake embedders, lexical reranker."""
    settings = load_settings(environ={})
    text, image = FakeTextEmbedder(), FakeImageEmbedder()
    retriever = Retriever(stores.vectors, text, image, LexicalReranker(), settings.retrieval)
    assistant = Assistant(
        settings,
        MockBackend(limits=settings.vlm),
        PromptRegistry(settings.prompts),
        retriever,
        stores.metadata,
    )
    return Services(
        settings=settings,
        users=dict(DEMO_USERS),
        assistant=assistant,
        stores=stores,
        models=Models(text, image, NoOcr()),
        extraction=ExtractionSettings(),
        upload_dir=upload_dir,
        jwt_secret=TEST_JWT_SECRET,
        demo_password=TEST_PASSWORD,
        user_hash_salt="sel-de-test",
        quota=RequestQuota(settings.budgets.user_requests_per_hour),
    )


@pytest.fixture()
def api_services(small_stores: Stores, tmp_path: Path) -> Services:
    """Services over the shared read-only stores (no upload in tests that use it)."""
    return make_services(small_stores, tmp_path / "uploads")


@pytest.fixture()
def upload_services(corpus: Path, tmp_path: Path) -> Services:
    """Services over fresh stores, for the tests that upload documents."""
    stores = index_small_corpus(corpus, tmp_path / "corpus")
    return make_services(stores, tmp_path / "uploads")


def login(client: TestClient, username: str) -> dict[str, str]:
    response = client.post("/v1/auth/login", data={"username": username, "password": TEST_PASSWORD})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


@pytest.fixture()
def login_as() -> Callable[[TestClient, str], dict[str, str]]:
    """Log a demo user in; returns the Authorization header."""
    return login
