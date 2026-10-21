"""Tests for maintidoc.text (value matching used by the corpus checks and the evaluation)."""

import pytest

from maintidoc.text import contains_value, normalize_for_match


def test_normalization_handles_spaces_and_superscripts() -> None:
    assert normalize_for_match("Débit\u00a0: 20\u00a0m³/h  ") == "débit : 20 m3/h"


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Seuil : 80 °C.", "80 °C"),
        ("toutes les 2\u00a0000\u00a0h de fonctionnement", "2 000 h"),
        ("Pression 6,0 bar ;", "6,0 bar"),
        ("COURANT 8,2 A", "8,2 a"),
    ],
)
def test_value_is_found(text: str, value: str) -> None:
    assert contains_value(text, value)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("toutes les 1 500 h", "500 h"),  # thousands
        ("pression maximale 12 bar", "2 bar"),  # digit before
        ("perte de charge 0,5 bar", "5 bar"),  # decimal
        ("pendant 10 secondes", "10 s"),  # word continues
        ("seuil à 85 °C", "80 °C"),  # hard negative: another model's value
    ],
)
def test_value_is_not_found_inside_another_quantity(text: str, value: str) -> None:
    assert not contains_value(text, value)
