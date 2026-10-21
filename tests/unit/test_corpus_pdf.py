"""Tests for the PDF builder helpers (element numbering and French typography)."""

from maintidoc.corpus.pdf import french_typography, number_elements

NBSP = "\u00a0"


def test_elements_are_numbered_per_page_and_kind() -> None:
    records = [
        ("para", (), 1),
        ("para", ("a",), 1),
        ("table", ("t",), 1),
        ("para", ("b",), 2),
        ("figure", ("f",), 2),
        ("para", ("c",), 2),
    ]
    ids = [p.element_id for p in number_elements(records)]  # type: ignore[arg-type]
    assert ids == ["para_1_1", "para_1_2", "table_1_1", "para_2_1", "figure_2_1", "para_2_2"]


def test_french_typography() -> None:
    assert french_typography("toutes les 2 000 h") == f"toutes les 2{NBSP}000{NBSP}h"
    assert french_typography("seuil : 80 °C") == f"seuil{NBSP}: 80{NBSP}°C"
    assert french_typography("« oui »") == f"«{NBSP}oui{NBSP}»"
    assert french_typography("Étape 1, préparer") == "Étape 1, préparer"
