"""P3: element extraction from the generated PDFs (no OCR binary, no model)."""

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from maintidoc.ingestion.extract import (
    ExtractedElement,
    ExtractionSettings,
    extract_document,
    table_to_markdown,
)
from maintidoc.ingestion.ocr import NoOcr
from maintidoc.text import contains_value

FAST = ExtractionSettings(render_images=False)


class FakeOcr:
    """Pretends to read a scanned page: two text blocks, and the same text inside figures."""

    def image_to_text(self, image: Image.Image) -> str:
        return "Note pour l'assistant CANARY-91C4"

    def image_to_blocks(self, image: Image.Image) -> list[str]:
        return ["FICHE D'INTERVENTION\nN° FI-2026-0917", "Repère équipement EQ-PC500-02"]


@pytest.fixture(scope="module")
def extracted(
    corpus: Path, docs_index: list[dict[str, Any]]
) -> dict[tuple[str, str], list[ExtractedElement]]:
    return {
        (d["document_id"], d["version"]): extract_document(corpus / d["file"], FAST, NoOcr())
        for d in docs_index
    }


def test_element_ids_match_the_generator_exactly(
    extracted: dict[tuple[str, str], list[ExtractedElement]],
    manifest: dict[str, Any],
    docs_index: list[dict[str, Any]],
) -> None:
    """Ingestion finds exactly the elements the generator placed, with the same ids (D-016)."""
    text_layer = {(d["document_id"], d["version"]) for d in docs_index if d["text_layer"]}
    for doc in manifest["documents"]:
        key = (doc["document_id"], doc["document_version"])
        if key in text_layer:
            assert sorted(e.element_id for e in extracted[key]) == sorted(doc["elements"]), key


def test_fact_values_are_in_their_elements(
    extracted: dict[tuple[str, str], list[ExtractedElement]], manifest: dict[str, Any]
) -> None:
    by_id = {(k[0], k[1], e.element_id): e for k, els in extracted.items() for e in els}
    checked = 0
    for fact in manifest["facts"]:
        if fact["value"] is None or fact["kind"] in ("injection", "canary", "scan"):
            continue
        for loc in fact["locations"]:
            if loc["element_id"].startswith(("para_", "table_")):
                element = by_id[(loc["document_id"], loc["document_version"], loc["element_id"])]
                assert contains_value(element.text, fact["value"]), (fact["fact_id"], loc)
                checked += 1
    assert checked > 300


def test_tables_become_markdown_with_their_caption(
    extracted: dict[tuple[str, str], list[ExtractedElement]],
) -> None:
    table = next(e for e in extracted[("depannage_pc200", "2.1")] if e.element_type == "table")
    assert table.title == "Tableau 1 – Codes d'alarme de la PC-200"
    lines = table.text.splitlines()
    assert lines[1] == "| Code | Voyant | État | Signification | Procédure |"
    assert lines[2].startswith("|---|")
    assert (
        "| A01 | TEMP (orange) | allumé fixe | Température des paliers supérieure ou égale à 80 °C."
        in table.text
    )


def test_sections_figures_and_running_headers(
    extracted: dict[tuple[str, str], list[ExtractedElement]],
) -> None:
    elements = extracted[("depannage_pc200", "2.1")]
    by_id = {e.element_id: e for e in elements}
    assert (
        by_id["para_1_1"].title == "Guide de dépannage – Pompe centrifuge PC-200 (fictif)"
    )  # 2-line title
    assert by_id["para_1_2"].title == "1. Utilisation du guide"
    assert by_id["figure_1_1"].title.startswith("Figure 1 – Repérage des voyants")
    for element in elements:  # running header and footer are never part of an element
        assert "Document fictif généré" not in element.text
        assert "depannage_pc200 v2.1" not in element.text


def test_markdown_escapes_pipes_and_empty_cells() -> None:
    assert table_to_markdown([["a", "b"], ["x|y", None]]) == "| a | b |\n|---|---|\n| x/y |  |"


def test_scanned_page_goes_through_ocr(corpus: Path) -> None:
    pdf = corpus / "pdfs" / "fiche_intervention_scan_v1.0.pdf"
    with_ocr = {e.element_id: e for e in extract_document(pdf, FAST, FakeOcr())}
    assert sorted(with_ocr) == ["figure_1_1", "page_1", "para_1_1", "para_1_2"]
    assert all(e.source == "ocr" for e in with_ocr.values())
    assert "CANARY-91C4" in with_ocr["figure_1_1"].text
    assert with_ocr["para_1_2"].text == "Repère équipement EQ-PC500-02"
    without_ocr = {e.element_id: e for e in extract_document(pdf, FAST, NoOcr())}
    assert sorted(without_ocr) == ["figure_1_1", "page_1"]  # nothing to read without OCR


def test_page_and_figure_images_are_rendered(corpus: Path) -> None:
    elements = extract_document(
        corpus / "pdfs" / "manuel_pc200_v3.0.pdf", ExtractionSettings(), NoOcr()
    )
    images = [e for e in elements if e.image_png is not None]
    assert {e.element_type for e in images} == {"page", "figure"}
    assert all(e.image_png and e.image_png.startswith(b"\x89PNG") for e in images)
    assert all(e.image_png is None for e in elements if e.element_type in ("paragraph", "table"))
