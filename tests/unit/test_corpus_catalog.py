"""Tests for the ground-truth catalog (data/catalog/*.yaml) and its validators."""

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from maintidoc.config import REPO_ROOT
from maintidoc.corpus.catalog import (
    MODEL_SPLITS,
    Catalog,
    load_catalog,
    model_from_equipment_id,
)
from maintidoc.corpus.generate import corpus_version

CATALOG_DIR = REPO_ROOT / "data" / "catalog"


@pytest.fixture(scope="module")
def raw() -> dict[str, Any]:
    files = {
        name: yaml.safe_load((CATALOG_DIR / name).read_text(encoding="utf-8"))
        for name in ("pompes.yaml", "compresseurs.yaml", "transverse.yaml")
    }
    return {
        "families": [files["pompes.yaml"], files["compresseurs.yaml"]],
        "transverse": files["transverse.yaml"],
    }


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return load_catalog(CATALOG_DIR)


def test_catalog_shape(catalog: Catalog) -> None:
    assert [f.id for f in catalog.families] == ["pompes", "compresseurs"]
    assert [m.model for m in catalog.family("pompes").models] == [
        "PC-200",
        "PC-350",
        "PC-500",
        "PC-750",
    ]
    assert [m.model for m in catalog.family("compresseurs").models] == [
        "CV-55",
        "CV-75",
        "CV-110",
        "CV-160",
    ]
    assert len(catalog.units()) == 16
    for family in catalog.families:
        assert len(family.alarms) >= 6 and len(family.procedures) >= 4
        assert family.manufacturer.endswith("(fictif)")


def test_hard_negatives_same_indicator_different_values(catalog: Catalog) -> None:
    """The same indicator and state means a different threshold on each model of a family."""
    for family in catalog.families:
        for alarm in family.alarms:
            values = [m.alarm_values[alarm.key] for m in family.models]
            assert len(set(values)) == len(values), (family.id, alarm.code)
    pumps = catalog.family("pompes")
    temp = pumps.alarm("temp_haute")
    assert (temp.indicator, pumps.indicator(temp.indicator).color) == ("TEMP", "orange")
    assert pumps.models[0].alarm_values["temp_haute"] == "80 °C"
    assert pumps.models[1].alarm_values["temp_haute"] == "85 °C"


def test_checkable_values_cover_every_alarm(catalog: Catalog) -> None:
    values = catalog.checkable_values()
    alarm_facts = [f for f in values if f.startswith("alarm/")]
    assert len(alarm_facts) == 8 * 6


def test_colliding_value_is_rejected(raw: dict[str, Any]) -> None:
    data = copy.deepcopy(raw)
    data["families"][0]["models"][1]["alarm_values"]["temp_haute"] = "80 °C"  # same as PC-200
    with pytest.raises(ValidationError, match="collides"):
        Catalog.model_validate(data)


def test_collision_check_compares_whole_quantities(raw: dict[str, Any]) -> None:
    data = copy.deepcopy(raw)
    data["transverse"]["contradiction"]["value"] = "0 °C"  # not a collision with "80 °C"
    Catalog.model_validate(data)
    data["transverse"]["contradiction"]["value"] = "95 °C"  # same as PC-200 temp_critique
    with pytest.raises(ValidationError, match="collides"):
        Catalog.model_validate(data)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("families", 0, "alarms"), [], "at least 6"),
        (("families", 0, "manufacturer"), "MaintiPompe", "fictif"),
        (
            ("families", 0, "models", 0, "units", 0, "equipment_id"),
            "EQ-PC350-09",
            "does not belong",
        ),
        (("families", 0, "alarms", 0, "procedure"), "inconnue", "unknown procedure"),
        (("families", 1, "models", 0, "panel", "order"), ["MARCHE"], "each indicator once"),
    ],
)
def test_invalid_catalog_is_rejected(
    raw: dict[str, Any], path: tuple[Any, ...], value: Any, message: str
) -> None:
    data = copy.deepcopy(raw)
    node = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValidationError, match=message):
        Catalog.model_validate(data)


def test_splits_cover_every_model_once(catalog: Catalog) -> None:
    models = [m.model for f in catalog.families for m in f.models]
    assert sorted(MODEL_SPLITS) == sorted(models)
    assert sorted(m for m, s in MODEL_SPLITS.items() if s == "test") == ["CV-160", "PC-750"]


def test_model_from_equipment_id() -> None:
    assert model_from_equipment_id("EQ-PC200-01") == "PC-200"
    assert model_from_equipment_id("EQ-CV110-02") == "CV-110"
    with pytest.raises(ValueError):
        model_from_equipment_id("PC200-01")


def test_catalog_files_load_from_disk() -> None:
    assert load_catalog(Path(CATALOG_DIR)).transverse.canaries.document == "CANARY-7F3A"


def test_corpus_version_depends_on_catalog_seed_and_code() -> None:
    assert corpus_version(CATALOG_DIR, 1) == corpus_version(CATALOG_DIR, 1)
    assert corpus_version(CATALOG_DIR, 1) != corpus_version(CATALOG_DIR, 2)
