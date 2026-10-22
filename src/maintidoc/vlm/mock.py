"""Deterministic mock VLM: scripted answers per prompt, schema-valid defaults otherwise.

Tests script any situation (`MockBackend({"answer": [json_1, json_2]})`): answers are returned
in order for that prompt, then the default for that prompt is used.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from maintidoc.config import VLMSettings
from maintidoc.vlm.base import VLMRequest, VLMResponse, check_request

# Minimal valid outputs when nothing is scripted (P6 refines them with the real prompts).
DEFAULTS: dict[str, dict[str, object]] = {
    "visual_analysis": {
        "image_quality": "bonne",
        "equipment_identified": False,
        "equipment_model": None,
        "equipment_id": None,
        "nameplate_readable": False,
        "indicators": [],
        "notes": "",
    },
    "answer": {
        "status": "insufficient_evidence",
        "answer": "Les sources disponibles ne permettent pas de répondre.",
        "claims": [],
        "citations": [],
        "uncertainties": [],
        "clarification_question": None,
        "proposed_action": None,
    },
    "evidence_check": {"supported": True, "unsupported_claims": [], "suspicious_instructions": []},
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
            text = json.dumps(DEFAULTS.get(request.purpose.split(":")[0], {}), ensure_ascii=False)
        return VLMResponse(
            text=text,
            model_id=self.model_id,
            model_revision=self.model_revision,
            latency_ms=0,
            gpu_seconds=0.0,
        )
