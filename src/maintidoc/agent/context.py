"""Data blocks given to the model: documents, OCR text, MCP history, photo observations.

Everything here is data (hard rule 1). Delimiters inside the data are neutralized so a document
cannot close its block and pose as instructions. The total size stays under the context cap.
"""

from __future__ import annotations

import json
from typing import Any

from maintidoc.retrieval.retriever import Candidate, Evidence
from maintidoc.schemas import VisualAnalysis

EMPTY = "(aucun)"
MAX_ELEMENT_CHARS = 1500
SAFE_OPEN, SAFE_CLOSE = chr(0x2039) * 3, chr(0x203A) * 3


def neutralize(text: str) -> str:
    """Replace the block delimiters so data can never open or close a block."""
    # Single angle quotation marks (U+2039 / U+203A) look like the delimiters but are not them.
    return text.replace("<<<", SAFE_OPEN).replace(">>>", SAFE_CLOSE)


def element_header(index: int, candidate: Candidate) -> str:
    p = candidate.payload
    status = "remplacé" if candidate.superseded else "en vigueur"
    return (
        f"[{index}] document_id={p['document_id']} | version={p['document_version']} "
        f"| page={p['page']} | element_id={p['element_id']} | statut={status} "
        f"| type={p['element_type']}"
    )


def format_element(index: int, candidate: Candidate) -> str:
    p = candidate.payload
    text = neutralize(str(p.get("text", "")))[:MAX_ELEMENT_CHARS]
    title = neutralize(str(p.get("document_title", "")))
    return f"{element_header(index, candidate)}\nDocument : {title}\n{text}"


def document_blocks(evidence: Evidence, max_chars: int) -> tuple[str, str]:
    """(native documents, OCR text): elements in rank order until the size budget is used."""
    native: list[str] = []
    ocr: list[str] = []
    used = 0
    for index, candidate in enumerate(evidence.texts + evidence.visuals, start=1):
        entry = format_element(index, candidate)
        if used + len(entry) > max_chars:
            break
        used += len(entry)
        (ocr if candidate.payload.get("source") == "ocr" else native).append(entry)
    return "\n\n".join(native) or EMPTY, "\n\n".join(ocr) or EMPTY


def observations_block(visual: VisualAnalysis | None) -> str:
    if visual is None:
        return "Aucune photo fournie."
    lit = (
        ", ".join(f"{i.label} {i.color} {i.state}" for i in visual.indicators)
        or "aucun voyant relevé"
    )
    lines = [
        f"Qualité de l'image : {visual.image_quality}",
        f"Modèle lu : {visual.equipment_model or 'non lisible'}",
        f"Repère lu sur la plaque : {visual.equipment_id or 'non lisible'}",
        f"Voyants : {lit}",
    ]
    if visual.notes:
        lines.append(f"Remarques : {visual.notes}")
    return neutralize("\n".join(lines))


def history_block(history: list[dict[str, Any]] | None) -> str:
    if not history:
        return EMPTY
    return neutralize(json.dumps(history, ensure_ascii=False, indent=1))


def equipment_line(equipment_id: str | None, model: str | None, source: str) -> str:
    if equipment_id:
        return f"modèle {model}, repère {equipment_id} ({source})"
    if model:
        return f"modèle {model} ({source}), repère inconnu"
    return "non identifié"
