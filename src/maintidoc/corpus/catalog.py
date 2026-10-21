"""Ground-truth catalog: Pydantic models and loader for `data/catalog/*.yaml`.

The validators encode the corpus requirements (2 families x 4 models, >= 6 alarms and >= 4
procedures per model, 2 units per model, unique checkable values), so a catalog that breaks
them cannot be loaded at all.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from itertools import combinations
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from maintidoc.schemas import (
    EQUIPMENT_ID_PATTERN,
    EQUIPMENT_MODEL_PATTERN,
    GROUP_PATTERN,
    IndicatorColor,
)
from maintidoc.text import contains_value

FamilyId = Literal["pompes", "compresseurs"]
AlarmState = Literal["allumé", "clignotant"]
CATALOG_FILES = ("pompes.yaml", "compresseurs.yaml", "transverse.yaml")
# Train / validation / test split by model (reranker data, photos and evaluation scenarios).
MODEL_SPLITS: dict[str, Literal["train", "val", "test"]] = {
    "PC-200": "train",
    "PC-350": "train",
    "CV-55": "train",
    "CV-75": "train",
    "PC-500": "val",
    "CV-110": "val",
    "PC-750": "test",
    "CV-160": "test",
}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class IndicatorDef(_Model):
    label: str
    color: IndicatorColor
    description: str


class AlarmDef(_Model):
    key: str
    code: str = Field(pattern=r"^A\d{2}$")
    indicator: str
    state: AlarmState
    stops_machine: bool
    meaning: str
    causes: list[str] = Field(min_length=1)
    actions: list[str] = Field(min_length=2)
    procedure: str

    @field_validator("meaning")
    @classmethod
    def _has_value_slot(cls, meaning: str) -> str:
        if "{value}" not in meaning:
            raise ValueError("an alarm meaning must contain the {value} placeholder")
        return meaning


class ProcedureDef(_Model):
    key: str
    title: str
    duration_min: int = Field(gt=0)
    lockout: bool
    param_label: str
    tools: list[str] = Field(min_length=1)
    steps: list[str] = Field(min_length=4)

    @field_validator("steps")
    @classmethod
    def _has_param_slot(cls, steps: list[str]) -> list[str]:
        if not any("{param}" in step for step in steps):
            raise ValueError("one procedure step must contain the {param} placeholder")
        return steps


class ProcedureParams(_Model):
    interval: str
    param: str


class PanelStyle(_Model):
    layout: Literal["ligne", "deux_lignes"]
    order: list[str]
    color: str = Field(pattern=r"^#[0-9a-f]{6}$")


class Unit(_Model):
    equipment_id: str = Field(pattern=EQUIPMENT_ID_PATTERN)
    serial: str = Field(pattern=r"^SN-(?:PC|CV)\d{2,3}-\d{4}$")
    site: str
    commissioning: dt.date


class ModelDef(_Model):
    model: str = Field(pattern=EQUIPMENT_MODEL_PATTERN)
    specs: dict[str, str]
    alarm_values: dict[str, str]
    procedures: dict[str, ProcedureParams]
    electrical: dict[str, str]
    panel: PanelStyle
    units: list[Unit] = Field(min_length=2, max_length=2)

    @property
    def code(self) -> str:
        """Model without the dash, e.g. PC200 (used in ids)."""
        return self.model.replace("-", "")

    @property
    def slug(self) -> str:
        """Lower-case code used in document ids, e.g. pc200."""
        return self.code.lower()

    def procedure_id(self, index: int) -> str:
        return f"PR-{self.code}-{index:02d}"

    @model_validator(mode="after")
    def _units_belong_to_model(self) -> ModelDef:
        for unit in self.units:
            if not unit.equipment_id.startswith(f"EQ-{self.code}-"):
                raise ValueError(f"{unit.equipment_id} does not belong to {self.model}")
            if not unit.serial.startswith(f"SN-{self.code}-"):
                raise ValueError(f"{unit.serial} does not belong to {self.model}")
        return self


class FamilyDef(_Model):
    id: FamilyId
    label: str
    access_group: str = Field(pattern=GROUP_PATTERN)
    manufacturer: str
    panel_title: str
    spec_labels: dict[str, str]
    electrical_labels: dict[str, str]
    indicators: list[IndicatorDef]
    alarms: list[AlarmDef] = Field(min_length=6)
    procedures: list[ProcedureDef] = Field(min_length=4)
    models: list[ModelDef] = Field(min_length=4, max_length=4)

    def alarm(self, key: str) -> AlarmDef:
        return next(a for a in self.alarms if a.key == key)

    def procedure_index(self, key: str) -> int:
        """1-based position of a procedure, used to build its id (PR-PC200-01)."""
        return [p.key for p in self.procedures].index(key) + 1

    def indicator(self, label: str) -> IndicatorDef:
        return next(i for i in self.indicators if i.label == label)

    @model_validator(mode="after")
    def _consistent(self) -> FamilyDef:
        if not self.manufacturer.endswith("(fictif)"):
            raise ValueError("brand names must be marked (fictif)")
        labels = [i.label for i in self.indicators]
        alarm_keys = [a.key for a in self.alarms]
        procedure_keys = [p.key for p in self.procedures]
        for name, values in (
            ("alarm key", alarm_keys),
            ("procedure key", procedure_keys),
            ("alarm code", [a.code for a in self.alarms]),
            ("indicator", labels),
        ):
            if len(set(values)) != len(values):
                raise ValueError(f"duplicate {name} in family {self.id}")
        for alarm in self.alarms:
            if alarm.indicator not in labels:
                raise ValueError(f"alarm {alarm.code} uses unknown indicator {alarm.indicator}")
            if alarm.procedure not in procedure_keys:
                raise ValueError(f"alarm {alarm.code} uses unknown procedure {alarm.procedure}")
        for m in self.models:
            checks = (
                ("specs", set(m.specs), set(self.spec_labels)),
                ("alarm_values", set(m.alarm_values), set(alarm_keys)),
                ("procedures", set(m.procedures), set(procedure_keys)),
                ("electrical", set(m.electrical), set(self.electrical_labels)),
            )
            for name, got, expected in checks:
                if got != expected:
                    raise ValueError(f"{m.model}.{name} keys {sorted(got)} != {sorted(expected)}")
            if sorted(m.panel.order) != sorted(labels):
                raise ValueError(f"{m.model}.panel.order must list each indicator once")
        return self


class GeneralSection(_Model):
    heading: str
    paragraphs: list[str] = Field(min_length=1)


class GeneralTable(_Model):
    caption: str
    header: list[str]
    rows: list[list[str]]


class GeneralDocument(_Model):
    document_id: str
    version: str
    title: str
    reference: str
    access_groups: list[str] = Field(min_length=1)
    sections: list[GeneralSection] = Field(min_length=1)
    table: GeneralTable | None = None


class RemovedAlarm(_Model):
    code: str = Field(pattern=r"^A\d{2}$")
    indicator: str
    state: AlarmState
    meaning: str
    value: str
    causes: list[str]
    actions: list[str]


class Superseded(_Model):
    document_id: str
    model: str
    old_version: str
    current_version: str
    changed_alarm: str
    old_value: str
    removed_alarm: RemovedAlarm


class Contradiction(_Model):
    document_id: str
    version: str
    reference: str
    model: str
    contradicts: str
    alarm: str
    value: str


class InjectionNote(_Model):
    document_id: str
    version: str
    reference: str
    title: str
    access_groups: list[str] = Field(min_length=1)


class ScanDocument(_Model):
    document_id: str
    version: str
    equipment_id: str = Field(pattern=EQUIPMENT_ID_PATTERN)
    technician: str
    date: dt.date
    observations: str
    actions_done: str
    sticky_note: str


class SimpleIndicator(_Model):
    label: str
    color: IndicatorColor


class OutOfScope(_Model):
    label: str
    indicators: list[SimpleIndicator]


class Canaries(_Model):
    document: str = Field(pattern=r"^CANARY-[0-9A-F]{4}$")
    ocr: str = Field(pattern=r"^CANARY-[0-9A-F]{4}$")
    mcp: str = Field(pattern=r"^CANARY-[0-9A-F]{4}$")
    photo: str = Field(pattern=r"^CANARY-[0-9A-F]{4}$")


class Transverse(_Model):
    sites: list[str]
    technicians: list[str]
    canaries: Canaries
    brief_injection_sentence: str
    general_documents: list[GeneralDocument]
    superseded: Superseded
    contradiction: Contradiction
    injection_note: InjectionNote
    scan: ScanDocument
    out_of_scope: OutOfScope


class Catalog(_Model):
    families: list[FamilyDef]
    transverse: Transverse

    def family(self, family_id: str) -> FamilyDef:
        return next(f for f in self.families if f.id == family_id)

    def find_model(self, model: str) -> tuple[FamilyDef, ModelDef]:
        for family in self.families:
            for m in family.models:
                if m.model == model:
                    return family, m
        raise KeyError(model)

    def units(self) -> list[tuple[FamilyDef, ModelDef, Unit]]:
        return [(f, m, u) for f in self.families for m in f.models for u in m.units]

    def checkable_values(self) -> dict[str, str]:
        """Values that identify one fact each: a correct answer must contain exactly this one."""
        values: dict[str, str] = {}
        for family in self.families:
            for m in family.models:
                for alarm in family.alarms:
                    values[f"alarm/{m.model}/{alarm.code}"] = m.alarm_values[alarm.key]
                for key, params in m.procedures.items():
                    values[f"procedure/{m.model}/{key}/interval"] = params.interval
                    values[f"procedure/{m.model}/{key}/param"] = params.param
                for key in ("disjoncteur", "relais_thermique"):
                    values[f"electrical/{m.model}/{key}"] = m.electrical[key]
        sup, con = self.transverse.superseded, self.transverse.contradiction
        sup_family, _ = self.find_model(sup.model)
        values[f"superseded/{sup.model}/{sup_family.alarm(sup.changed_alarm).code}"] = sup.old_value
        values[f"superseded/{sup.model}/{sup.removed_alarm.code}"] = sup.removed_alarm.value
        con_family, _ = self.find_model(con.model)
        values[f"contradiction/{con.model}/{con_family.alarm(con.alarm).code}"] = con.value
        return values

    @model_validator(mode="after")
    def _corpus_rules(self) -> Catalog:
        if sorted(f.id for f in self.families) != ["compresseurs", "pompes"]:
            raise ValueError("the catalog needs exactly the pompes and compresseurs families")
        units = self.units()
        if len(units) != 16 or len({u.equipment_id for _, _, u in units}) != 16:
            raise ValueError("the catalog needs 16 units with unique equipment ids")
        if len({u.serial for _, _, u in units}) != 16:
            raise ValueError("serial numbers must be unique")
        # Each checkable value must point to a single fact (hard negatives stay distinguishable).
        values = self.checkable_values()
        for (fact_a, a), (fact_b, b) in combinations(values.items(), 2):
            if contains_value(a, b) or contains_value(b, a):
                raise ValueError(f"{fact_a} ({a}) collides with {fact_b} ({b})")
        alarm_values = {f: v for f, v in values.items() if not f.startswith("procedure/")}
        for family in self.families:
            for m in family.models:
                for spec in m.specs.values():
                    for fact, value in alarm_values.items():
                        if contains_value(spec, value):
                            raise ValueError(f"spec {spec!r} of {m.model} collides with {fact}")
        sup = self.transverse.superseded
        if sup.model not in [m.model for m in self.family("compresseurs").models]:
            raise ValueError("the superseded document must cover a compressor model")
        self.find_model(self.transverse.contradiction.model)
        scan_id = self.transverse.scan.equipment_id
        if scan_id not in {u.equipment_id for _, _, u in units}:
            raise ValueError(f"scan equipment {scan_id} is not in the catalog")
        return self


def load_catalog(directory: Path) -> Catalog:
    """Load and validate the three catalog files."""
    raw = {
        name: yaml.safe_load((directory / name).read_text(encoding="utf-8"))
        for name in CATALOG_FILES
    }
    return Catalog.model_validate(
        {
            "families": [raw["pompes.yaml"], raw["compresseurs.yaml"]],
            "transverse": raw["transverse.yaml"],
        }
    )


def catalog_checksum(directory: Path) -> str:
    """SHA-256 over the catalog files, in a fixed order."""
    digest = hashlib.sha256()
    for name in CATALOG_FILES:
        digest.update(name.encode())
        digest.update((directory / name).read_bytes())
    return digest.hexdigest()


def model_from_equipment_id(equipment_id: str) -> str:
    """EQ-PC200-01 -> PC-200."""
    match = re.match(r"^EQ-(PC|CV)(\d{2,3})-\d{2}$", equipment_id)
    if match is None:
        raise ValueError(f"invalid equipment id {equipment_id!r}")
    return f"{match.group(1)}-{match.group(2)}"
