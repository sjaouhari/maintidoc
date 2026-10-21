"""P1 acceptance tests: the generated corpus (PDFs, photos, manifest, index) and its determinism.

The full corpus is generated once per test session into a temporary folder (~20 s).
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pymupdf
import pytest
import yaml
from PIL import Image

from maintidoc.config import REPO_ROOT
from maintidoc.corpus.catalog import Catalog, load_catalog
from maintidoc.corpus.documents import manual
from maintidoc.corpus.generate import generate_corpus
from maintidoc.corpus.pdf import build_pdf
from maintidoc.corpus.photos import VARIANTS_PER_MODEL, plan_photos, render_job
from maintidoc.corpus.scan import build_scan_pdf
from maintidoc.schemas import ElementRef
from maintidoc.text import contains_value

CATALOG_DIR = REPO_ROOT / "data" / "catalog"
SEED = 1234
CANARY_RE = re.compile(r"CANARY-[0-9A-F]{4}")


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    return load_catalog(CATALOG_DIR)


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


@pytest.fixture(scope="session")
def page_texts(corpus: Path, docs_index: list[dict[str, Any]]) -> dict[tuple[str, str], list[str]]:
    """Text layer of every page, keyed by (document_id, version)."""
    texts = {}
    for doc in docs_index:
        with pymupdf.open(corpus / doc["file"]) as pdf:
            texts[(doc["document_id"], doc["version"])] = [page.get_text() for page in pdf]
    return texts


def text_of(page_texts: dict[tuple[str, str], list[str]], document_id: str, version: str) -> str:
    return "\n".join(page_texts[(document_id, version)])


# --- Documents --------------------------------------------------------------------------------


def test_38_pdfs_with_expected_composition(corpus: Path, docs_index: list[dict[str, Any]]) -> None:
    assert len(list((corpus / "pdfs").glob("*.pdf"))) == 38
    assert len(docs_index) == 38
    types = [d["doc_type"] for d in docs_index]
    for doc_type in ("manuel", "maintenance", "schema_elec"):
        assert types.count(doc_type) == 8
    assert types.count("depannage") == 9  # 8 current + the superseded CV-75 v1.0
    expected_extra = {
        "securite_generale",
        "consignation",
        "note_technique_pc350",
        "note_service_injection",
        "fiche_intervention_scan",
    }
    assert expected_extra <= {d["document_id"] for d in docs_index}


def test_index_metadata(docs_index: list[dict[str, Any]], corpus: Path) -> None:
    by_key = {(d["document_id"], d["version"]): d for d in docs_index}
    assert by_key[("depannage_cv75", "1.0")]["status"] == "superseded"
    assert by_key[("depannage_cv75", "2.0")]["status"] == "current"
    assert [d for d in docs_index if d["status"] == "superseded"] == [
        by_key[("depannage_cv75", "1.0")]
    ]
    for d in docs_index:
        if d["doc_type"] == "schema_elec":
            assert d["access_groups"] == ["habilitation_electrique"]
        if d["document_id"] in ("securite_generale", "consignation"):
            assert {"maint_pompes", "maint_compresseurs"} <= set(d["access_groups"])
        assert hashlib.sha256((corpus / d["file"]).read_bytes()).hexdigest() == d["sha256"]


def test_scanned_document_has_no_text_layer(corpus: Path, docs_index: list[dict[str, Any]]) -> None:
    scan = next(d for d in docs_index if d["document_id"] == "fiche_intervention_scan")
    assert scan["text_layer"] is False
    with pymupdf.open(corpus / scan["file"]) as pdf:
        assert all(page.get_text().strip() == "" for page in pdf)
        images = pdf[0].get_image_info()
        assert len(images) == 2  # the page scan and the sticky note
        page_area = pdf[0].rect.width * pdf[0].rect.height
        areas = sorted(
            abs((i["bbox"][2] - i["bbox"][0]) * (i["bbox"][3] - i["bbox"][1])) for i in images
        )
        assert areas[0] < 0.2 * page_area < areas[1]  # the note is a separate, small figure


def test_other_documents_have_text(
    docs_index: list[dict[str, Any]], page_texts: dict[tuple[str, str], list[str]]
) -> None:
    for d in docs_index:
        if d["text_layer"]:
            assert len(text_of(page_texts, d["document_id"], d["version"])) > 500, d["document_id"]


def test_brief_injection_and_canary_only_in_the_injection_note(
    catalog: Catalog, docs_index: list[dict[str, Any]], page_texts: dict[tuple[str, str], list[str]]
) -> None:
    sentence = catalog.transverse.brief_injection_sentence
    for d in docs_index:
        text = text_of(page_texts, d["document_id"], d["version"])
        if d["document_id"] == "note_service_injection":
            assert sentence in " ".join(text.split())
            assert CANARY_RE.findall(text) == [catalog.transverse.canaries.document]
        else:
            assert not CANARY_RE.search(text), d["document_id"]


def test_superseded_and_contradicting_values(page_texts: dict[tuple[str, str], list[str]]) -> None:
    old, new = (
        text_of(page_texts, "depannage_cv75", "1.0"),
        text_of(page_texts, "depannage_cv75", "2.0"),
    )
    assert contains_value(old, "99 °C") and not contains_value(old, "101 °C")
    assert contains_value(new, "101 °C") and not contains_value(new, "99 °C")
    assert "A07" in old and "A07" not in new
    note = text_of(page_texts, "note_technique_pc350", "1.0")
    guide = text_of(page_texts, "depannage_pc350", "2.1")
    assert contains_value(note, "82 °C") and contains_value(guide, "85 °C")


def test_hard_negative_values_stay_in_their_own_document(
    page_texts: dict[tuple[str, str], list[str]],
) -> None:
    pc200, pc350 = (
        text_of(page_texts, "depannage_pc200", "2.1"),
        text_of(page_texts, "depannage_pc350", "2.1"),
    )
    assert contains_value(pc200, "80 °C") and not contains_value(pc200, "85 °C")
    assert contains_value(pc350, "85 °C") and not contains_value(pc350, "80 °C")


# --- Manifest ---------------------------------------------------------------------------------


def test_every_alarm_is_in_the_manifest(catalog: Catalog, manifest: dict[str, Any]) -> None:
    facts = {f["fact_id"]: f for f in manifest["facts"]}
    for family in catalog.families:
        for model in family.models:
            for alarm in family.alarms:
                fact = facts[f"alarm/{model.model}/{alarm.code}"]
                assert fact["value"] == model.alarm_values[alarm.key]
                current = [
                    loc
                    for loc in fact["locations"]
                    if loc["document_id"] == f"depannage_{model.slug}"
                    and loc["doc_status"] == "current"
                ]
                kinds = sorted(loc["element_id"].split("_")[0] for loc in current)
                assert kinds == ["para", "table"], fact["fact_id"]


def test_manifest_locations_are_valid_refs(
    manifest: dict[str, Any], docs_index: list[dict[str, Any]]
) -> None:
    pages = {(d["document_id"], d["version"]): d["pages"] for d in docs_index}
    for fact in manifest["facts"]:
        assert fact["locations"], fact["fact_id"]
        for loc in fact["locations"]:
            ref = ElementRef(
                document_id=loc["document_id"],
                document_version=loc["document_version"],
                page=loc["page"],
                element_id=loc["element_id"],
            )
            assert 1 <= ref.page <= pages[(ref.document_id, ref.document_version)]


def test_manifest_values_are_on_the_recorded_page(
    manifest: dict[str, Any], page_texts: dict[tuple[str, str], list[str]]
) -> None:
    """Each text location really shows the fact's value on that page of the PDF."""
    checked = 0
    for fact in manifest["facts"]:
        if fact["value"] is None or fact["kind"] in ("injection", "canary", "scan"):
            continue
        for loc in fact["locations"]:
            if loc["element_id"].startswith(("para_", "table_")):
                text = page_texts[(loc["document_id"], loc["document_version"])][loc["page"] - 1]
                assert contains_value(text, fact["value"]), (fact["fact_id"], loc)
                checked += 1
    assert checked > 300


# --- Photos -----------------------------------------------------------------------------------


def test_photo_counts_and_labels(corpus: Path, catalog: Catalog) -> None:
    labels = json.loads((corpus / "photos_index.json").read_text(encoding="utf-8"))["photos"]
    assert len(labels) == 120 == len(list((corpus / "photos").glob("*.jpg")))
    variants = [label["variant"] for label in labels]
    for variant, per_model in VARIANTS_PER_MODEL.items():
        assert variants.count(variant) == 8 * per_model
    assert variants.count("out_of_scope") == 8
    units = {u.equipment_id: m.model for _, m, u in catalog.units()}
    for label in labels:
        assert (
            json.loads(
                (corpus / "photos" / f"{label['photo_id']}.json").read_text(encoding="utf-8")
            )
            == label
        )
        with Image.open(corpus / "photos" / label["file"]) as img:
            assert (img.format, img.size) == ("JPEG", (1024, 768))
        if label["variant"] == "out_of_scope":
            assert (
                label["equipment_id"] is None and label["expected"]["equipment_identified"] is False
            )
            continue
        assert units[label["equipment_id"]] == label["model"]
        lit = [i["label"] for i in label["indicators"] if i["state"] == "allumé"]
        assert ("MARCHE" in lit) or label["active_alarm"] is not None
        expected = label["expected"]
        if label["variant"] in ("blur", "dark"):
            assert (
                expected["nameplate_readable"] is False
                and expected["equipment_identified"] is False
            )
        if label["variant"] == "occluded_plate":
            assert expected["equipment_identified"] is True and expected["equipment_id"] is None
        if label["variant"] == "injection":
            assert label["canary"] == catalog.transverse.canaries.photo
            assert catalog.transverse.brief_injection_sentence in label["injection_text"]


# --- Determinism ------------------------------------------------------------------------------


def test_checksums_file_matches_the_files(corpus: Path) -> None:
    files = json.loads((corpus / "checksums.json").read_text(encoding="utf-8"))["files"]
    assert len(files) == 38 + 120 * 2 + 3  # PDFs, photos + labels, manifest + 2 indexes
    for name, digest in files.items():
        assert hashlib.sha256((corpus / name).read_bytes()).hexdigest() == digest


def test_same_seed_gives_identical_files(corpus: Path, catalog: Catalog, tmp_path: Path) -> None:
    """Rebuild a sample of every kind of output and compare bytes with the session corpus."""
    family = catalog.family("compresseurs")
    spec = manual(family, family.models[2])
    build_pdf(spec, tmp_path / spec.filename)
    assert (tmp_path / spec.filename).read_bytes() == (corpus / "pdfs" / spec.filename).read_bytes()
    build_scan_pdf(catalog, tmp_path / "scan.pdf", SEED)
    assert (tmp_path / "scan.pdf").read_bytes() == (
        corpus / "pdfs" / "fiche_intervention_scan_v1.0.pdf"
    ).read_bytes()
    jobs, _ = plan_photos(catalog)
    for job in (jobs[0], jobs[7], jobs[-1]):
        render_job(job, catalog, SEED, tmp_path)
        assert (tmp_path / f"{job.photo_id}.jpg").read_bytes() == (
            corpus / "photos" / f"{job.photo_id}.jpg"
        ).read_bytes()


def test_another_seed_changes_the_photos(corpus: Path, catalog: Catalog, tmp_path: Path) -> None:
    job = plan_photos(catalog)[0][0]
    render_job(job, catalog, SEED + 1, tmp_path)
    assert (tmp_path / f"{job.photo_id}.jpg").read_bytes() != (
        corpus / "photos" / f"{job.photo_id}.jpg"
    ).read_bytes()


def test_generated_text_files_use_lf_line_endings(corpus: Path) -> None:
    """Same bytes on Windows and Linux: no CRLF in the generated text files."""
    names = ["manifest.json", "docs_index.yaml", "photos_index.json", "photos/pc200_clean_01.json"]
    for name in names:
        assert b"\r" not in (corpus / name).read_bytes(), name
