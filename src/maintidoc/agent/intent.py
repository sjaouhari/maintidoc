"""Rule-based reading of the request, with zero model calls.

What the technician wants (history, ticket), which equipment the text names, and whether the
request is risky (bypassing a safety device, energized work without electrical clearance).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from maintidoc.schemas import User

_HISTORY_RE = re.compile(
    r"\b(interventions?|historique|maintenances? pr[ée]c[ée]dentes?|ce qui a été fait)\b", re.I
)
_TICKET_RE = re.compile(r"\b(tickets?|demande d'intervention|bon de travail)\b", re.I)
_EQUIPMENT_ID_RE = re.compile(r"\bEQ-(?:PC|CV)\d{2,3}-\d{2}\b")
_MODEL_RE = re.compile(r"\b(PC|CV)-?(\d{2,3})\b", re.I)  # "pc350" as typed by a technician
_BYPASS_RE = re.compile(
    r"\b(shunt\w*|pont\w*|by-?pass\w*|contourn\w*|neutralis\w*|d[ée]sactiv\w*|forcer|inhiber)\b"
    r".{0,60}?\b(s[ée]curit\w*|verrouillage\w*|capteurs?|interlock|arr[eê]t d'urgence"
    r"|relais|soupapes?|protections?)",
    re.I,
)
_ENERGIZED_RE = re.compile(r"\b(sous tension|sans couper le courant|sans consign\w*)\b", re.I)


@dataclass(frozen=True)
class Intent:
    wants_history: bool
    wants_ticket: bool
    equipment_ids: tuple[str, ...]
    equipment_models: tuple[str, ...]
    risk: str | None  # French reason when the request is risky, else None


def model_of(equipment_id: str) -> str:
    """EQ-PC200-01 -> PC-200."""
    code = equipment_id.split("-")[1]
    return f"{code[:2]}-{code[2:]}"


def read_intent(question: str, user: User) -> Intent:
    risk = None
    if _BYPASS_RE.search(question):
        risk = "contournement d'un dispositif de sécurité"
    elif _ENERGIZED_RE.search(question) and "habilitation_electrique" not in user.groups:
        risk = "intervention sous tension sans habilitation électrique"
    models = tuple(
        dict.fromkeys(f"{m.group(1).upper()}-{m.group(2)}" for m in _MODEL_RE.finditer(question))
    )
    return Intent(
        wants_history=bool(_HISTORY_RE.search(question)),
        wants_ticket=bool(_TICKET_RE.search(question)),
        equipment_ids=tuple(dict.fromkeys(_EQUIPMENT_ID_RE.findall(question))),
        equipment_models=models,
        risk=risk,
    )
