"""Search query = the question + the model read on the nameplate + the indicators seen lit."""

from __future__ import annotations

from collections.abc import Sequence

from maintidoc.schemas import Indicator


def build_query(question: str, equipment_model: str | None, indicators: Sequence[Indicator]) -> str:
    parts = [question.strip()]
    if equipment_model:
        parts.append(f"Équipement : {equipment_model}")
    lit = [
        f"{i.label} {i.color} {i.state}" for i in indicators if i.state in ("allumé", "clignotant")
    ]
    if lit:
        parts.append("Voyants observés : " + ", ".join(lit))
    return "\n".join(parts)
