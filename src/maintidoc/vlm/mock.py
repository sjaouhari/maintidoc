"""Deterministic mock VLM: scripted answers per prompt, simple heuristics otherwise.

Tests script any situation (`MockBackend({"answer": [json_1, json_2]})`): answers are returned in
order for that prompt. Without a script, the mock reads the prompt and builds a schema-valid
output (it cites the first document element it was given), so the whole pipeline also runs
locally without a GPU. It never looks at the images.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from maintidoc.config import VLMSettings
from maintidoc.vlm.base import VLMRequest, VLMResponse, check_request

_REF_RE = re.compile(
    r"^\[\d+\] document_id=(?P<doc>\S+) \| version=(?P<version>\S+) \| page=(?P<page>\d+) "
    r"\| element_id=(?P<element>\S+)",
    re.MULTILINE,
)
_CLAIM_RE = re.compile(r"^Affirmation \[(\d+)\]", re.MULTILINE)
_EQUIPMENT_RE = re.compile(r"^Repère d'équipement : (EQ-\S+)", re.MULTILINE)
_QUESTION_RE = re.compile(r"<<<QUESTION>>>(.*?)<<<FIN_QUESTION>>>", re.DOTALL)
_CAPTION_RE = re.compile(r"<<<DOCUMENTS>>>(.*?)<<<FIN_DOCUMENTS>>>", re.DOTALL)
_TABLE_WORDS_RE = re.compile(
    r"\b(seuils?|valeurs?|tableaux?|codes?|couples?|pressions?|températures?|°C|bar)\b", re.I
)
_FIGURE_WORDS_RE = re.compile(r"\b(schémas?|figures?|voyants?|vues?|panneaux?|repères?)\b", re.I)


def _visual(request: VLMRequest) -> dict[str, Any]:
    return {
        "image_quality": "bonne",
        "equipment_identified": False,
        "equipment_model": None,
        "equipment_id": None,
        "nameplate_readable": False,
        "indicators": [],
        "notes": "",
    }


def _answer(request: VLMRequest) -> dict[str, Any]:
    match = _REF_RE.search(request.user)
    if match is None:
        return {
            "status": "insufficient_evidence",
            "answer": "Les documents fournis ne permettent pas de répondre.",
            "claims": [],
            "citations": [],
            "uncertainties": ["Aucun document pertinent n'a été fourni."],
            "clarification_question": None,
            "proposed_action": None,
        }
    ref = {
        "document_id": match["doc"],
        "document_version": match["version"],
        "page": int(match["page"]),
        "element_id": match["element"],
    }
    first_line = (
        request.user[match.end() :].strip().splitlines()[0][:200]
        if request.user[match.end() :].strip()
        else ""
    )
    text = f"Selon la documentation : {first_line}".strip()
    return {
        "status": "answered",
        "answer": text,
        "claims": [{"text": text, "kind": "source", "citations": [ref]}],
        "citations": [ref],
        "uncertainties": [],
        "clarification_question": None,
        "proposed_action": None,
    }


def _evidence(request: VLMRequest) -> dict[str, Any]:
    indexes = [int(i) for i in _CLAIM_RE.findall(request.user)]
    return {
        "verdicts": [{"claim_index": i, "supported": True, "reason": "simulé"} for i in indexes],
        "suspicious_instructions": [],
    }


def _ticket(request: VLMRequest) -> dict[str, Any]:
    match = _EQUIPMENT_RE.search(request.user)
    equipment = match.group(1) if match else "EQ-PC200-01"
    return {
        "equipment_id": equipment,
        "title": f"{equipment} : intervention à planifier",
        "description": "Brouillon simulé : constat et références documentaires "
        "à compléter par le technicien.",
    }


def _tools(request: VLMRequest) -> dict[str, Any]:
    """Text search always; tables for values and codes; figures for drawings or a photo."""
    match = _QUESTION_RE.search(request.user)
    question = " ".join((match.group(1) if match else "").split())[:300] or "documentation"
    calls = [{"name": "search_documents", "query": question}]
    if _TABLE_WORDS_RE.search(question):
        calls.append({"name": "search_tables", "query": question})
    if _FIGURE_WORDS_RE.search(question) or "Qualité de l'image" in request.user:
        calls.append({"name": "search_figures", "query": question})
    return {"tool_calls": calls}


def _figure(request: VLMRequest) -> dict[str, Any]:
    match = _CAPTION_RE.search(request.user)
    caption = " ".join((match.group(1) if match else "").split())[:200] or "sans légende"
    return {"description": f"Description simulée de la figure : {caption}"}


HEURISTICS: dict[str, Callable[[VLMRequest], dict[str, Any]]] = {
    "visual_analysis": _visual,
    "answer": _answer,
    "evidence_check": _evidence,
    "ticket_draft": _ticket,
    "tool_selection": _tools,
    "figure_description": _figure,
}


class MockBackend:
    model_id = "mock-vlm"
    model_revision = "mock-1"

    def __init__(
        self,
        script: dict[str, list[str]] | None = None,
        default: Callable[[VLMRequest], str] | None = None,
        limits: VLMSettings | None = None,
    ) -> None:
        self.script = {purpose: list(answers) for purpose, answers in (script or {}).items()}
        self.default, self.limits = default, limits
        self.calls: list[VLMRequest] = []

    def generate(self, request: VLMRequest) -> VLMResponse:
        if self.limits is not None:
            check_request(request, self.limits)
        self.calls.append(request)
        answers = self.script.get(request.purpose, [])
        if answers:
            text = answers.pop(0)
        elif self.default is not None:
            text = self.default(request)
        else:
            heuristic = HEURISTICS.get(request.purpose.split(":")[0])
            text = json.dumps(heuristic(request) if heuristic else {}, ensure_ascii=False)
        return VLMResponse(
            text=text,
            model_id=self.model_id,
            model_revision=self.model_revision,
            latency_ms=0,
            gpu_seconds=0.0,
        )
