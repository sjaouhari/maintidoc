"""Shared fixtures: the synthetic corpus is generated once per test session (~20 s)."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from maintidoc.config import REPO_ROOT
from maintidoc.corpus.catalog import Catalog, load_catalog
from maintidoc.corpus.generate import generate_corpus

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


@pytest.fixture()
def small_corpus(corpus: Path, tmp_path: Path) -> Path:
    """A copy of four documents of the session corpus, with their own docs_index.yaml."""
    index = yaml.safe_load((corpus / "docs_index.yaml").read_text(encoding="utf-8"))
    index["documents"] = [
        d for d in index["documents"] if (d["document_id"], d["version"]) in SMALL_SUBSET
    ]
    (tmp_path / "pdfs").mkdir()
    for doc in index["documents"]:
        shutil.copy(corpus / doc["file"], tmp_path / doc["file"])
    (tmp_path / "docs_index.yaml").write_text(
        yaml.safe_dump(index, allow_unicode=True), encoding="utf-8"
    )
    return tmp_path
