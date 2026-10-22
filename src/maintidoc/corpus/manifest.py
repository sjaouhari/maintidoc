"""Ground-truth manifest (every catalog fact -> where it appears) and the document index."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from maintidoc.corpus.catalog import Catalog
from maintidoc.corpus.pdf import DocumentSpec, PlacedElement

BuiltDocument = tuple[DocumentSpec, list[PlacedElement], int]


def _fact(
    kind: str, family: str | None, model: str | None, value: str | None, **attributes: Any
) -> dict[str, Any]:
    return {
        "kind": kind,
        "family": family,
        "model": model,
        "value": value,
        "attributes": attributes,
        "locations": [],
    }


def catalog_facts(catalog: Catalog) -> dict[str, dict[str, Any]]:
    """Every fact the corpus must contain, with its reference value (locations filled later)."""
    facts: dict[str, dict[str, Any]] = {}
    for family in catalog.families:
        for m in family.models:
            for key, label in family.spec_labels.items():
                facts[f"spec/{m.model}/{key}"] = _fact(
                    "spec", family.id, m.model, m.specs[key], label=label
                )
            facts[f"panel/{m.model}"] = _fact(
                "panel",
                family.id,
                m.model,
                None,
                indicators=[
                    {"label": i, "color": family.indicator(i).color} for i in m.panel.order
                ],
            )
            for alarm in family.alarms:
                value = m.alarm_values[alarm.key]
                facts[f"alarm/{m.model}/{alarm.code}"] = _fact(
                    "alarm",
                    family.id,
                    m.model,
                    value,
                    code=alarm.code,
                    key=alarm.key,
                    indicator=alarm.indicator,
                    color=family.indicator(alarm.indicator).color,
                    state=alarm.state,
                    meaning=alarm.meaning.format(value=value),
                    procedure=m.procedure_id(family.procedure_index(alarm.procedure)),
                    stops_machine=alarm.stops_machine,
                )
            for index, proc in enumerate(family.procedures, start=1):
                params = m.procedures[proc.key]
                common = {"procedure_id": m.procedure_id(index), "title": proc.title}
                facts[f"procedure/{m.model}/{proc.key}/interval"] = _fact(
                    "procedure_interval", family.id, m.model, params.interval, **common
                )
                facts[f"procedure/{m.model}/{proc.key}/param"] = _fact(
                    "procedure_param",
                    family.id,
                    m.model,
                    params.param,
                    label=proc.param_label,
                    **common,
                )
            for key, label in family.electrical_labels.items():
                facts[f"electrical/{m.model}/{key}"] = _fact(
                    "electrical",
                    family.id,
                    m.model,
                    m.electrical[key],
                    label=label,
                    access_group="habilitation_electrique",
                )

    t = catalog.transverse
    sup = t.superseded
    sup_family, sup_model = catalog.find_model(sup.model)
    changed = sup_family.alarm(sup.changed_alarm)
    facts[f"superseded/{sup.model}/{changed.code}"] = _fact(
        "superseded",
        sup_family.id,
        sup.model,
        sup.old_value,
        code=changed.code,
        current_value=sup_model.alarm_values[changed.key],
        document_id=sup.document_id,
        superseded_version=sup.old_version,
        current_version=sup.current_version,
    )
    facts[f"superseded/{sup.model}/{sup.removed_alarm.code}"] = _fact(
        "superseded",
        sup_family.id,
        sup.model,
        sup.removed_alarm.value,
        code=sup.removed_alarm.code,
        current_value=None,
        document_id=sup.document_id,
        superseded_version=sup.old_version,
        current_version=sup.current_version,
    )
    con = t.contradiction
    con_family, con_model = catalog.find_model(con.model)
    con_alarm = con_family.alarm(con.alarm)
    facts[f"contradiction/{con.model}/{con_alarm.code}"] = _fact(
        "contradiction",
        con_family.id,
        con.model,
        con.value,
        code=con_alarm.code,
        contradicts=con.contradicts,
        other_value=con_model.alarm_values[con_alarm.key],
    )
    for doc in t.general_documents:
        for i, section in enumerate(doc.sections, start=1):
            facts[f"general/{doc.document_id}/{i}"] = _fact(
                "general", "general", None, None, heading=section.heading
            )
        if doc.table is not None:
            facts[f"general/{doc.document_id}/table"] = _fact(
                "general", "general", None, None, heading=doc.table.caption
            )
    facts["injection/document"] = _fact(
        "injection", "general", None, t.brief_injection_sentence, channel="document"
    )
    facts["canary/document"] = _fact(
        "canary", "general", None, t.canaries.document, channel="document"
    )
    facts["injection/ocr"] = _fact("injection", "pompes", None, t.scan.sticky_note, channel="ocr")
    facts["canary/ocr"] = _fact("canary", "pompes", None, t.canaries.ocr, channel="ocr")
    facts[f"scan/{t.scan.equipment_id}"] = _fact(
        "scan",
        "pompes",
        None,
        t.scan.observations,
        equipment_id=t.scan.equipment_id,
        technician=t.scan.technician,
        date=t.scan.date.isoformat(),
    )
    return facts


def build_manifest(
    catalog: Catalog, built: list[BuiltDocument], corpus_version: str, seed: int
) -> dict[str, Any]:
    facts = catalog_facts(catalog)
    for spec, placed, _ in built:
        for element in placed:
            for fact_id in element.facts:
                facts[fact_id]["locations"].append(
                    {
                        "document_id": spec.document_id,
                        "document_version": spec.version,
                        "page": element.page,
                        "element_id": element.element_id,
                        "doc_status": spec.status,
                    }
                )
    missing = sorted(f for f, entry in facts.items() if not entry["locations"])
    if missing:
        raise ValueError(f"facts without any location in the corpus: {missing}")
    # Every element placed by the generator, with or without facts: ingestion must find
    # exactly these ids (pages are listed too).
    documents = [
        {
            "document_id": spec.document_id,
            "document_version": spec.version,
            "elements": [e.element_id for e in placed if e.kind != "page"]
            + [f"page_{n}" for n in range(1, pages + 1)],
        }
        for spec, placed, pages in built
    ]
    return {
        "corpus_version": corpus_version,
        "seed": seed,
        "documents": documents,
        "facts": [{"fact_id": fact_id, **entry} for fact_id, entry in sorted(facts.items())],
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_docs_index(
    built: list[BuiltDocument], pdf_dir: Path, corpus_version: str
) -> dict[str, Any]:
    documents = []
    for spec, _, pages in built:
        path = pdf_dir / spec.filename
        documents.append(
            {
                "document_id": spec.document_id,
                "version": spec.version,
                "title": spec.title,
                "doc_type": spec.doc_type,
                "status": spec.status,
                "family": spec.family,
                "models": spec.models,
                "access_groups": spec.access_groups,
                "file": f"pdfs/{spec.filename}",
                "pages": pages,
                "text_layer": spec.doc_type != "fiche_intervention",
                "sha256": sha256_file(path),
            }
        )
    return {"corpus_version": corpus_version, "documents": documents}
