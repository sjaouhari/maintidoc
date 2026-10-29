"""Photo analysis with the visual_analysis prompt: one model call, one repair at most."""

from __future__ import annotations

from PIL import Image

from maintidoc.agent.budgets import RequestBudget
from maintidoc.agent.context import neutralize
from maintidoc.agent.prompts import PromptRegistry
from maintidoc.schemas import VisualAnalysis
from maintidoc.vlm.base import VLMBackend, VLMRequest, VLMResponse
from maintidoc.vlm.structured import StructuredOutputError, generate_structured

# Used when the model output stays invalid after the repair: the policy then asks for a new photo.
UNREADABLE = VisualAnalysis(
    image_quality="inutilisable",
    equipment_identified=False,
    nameplate_readable=False,
    notes="Analyse de la photo impossible.",
)


def analyze_photo(
    backend: VLMBackend,
    registry: PromptRegistry,
    question: str,
    photo: Image.Image,
    budget: RequestBudget,
) -> tuple[VisualAnalysis, list[VLMResponse]]:
    prompt, _ = registry.get("visual_analysis")
    request = VLMRequest(
        "visual_analysis",
        prompt.system,
        prompt.render(question=neutralize(question)),
        images=[photo],
        max_new_tokens=prompt.max_new_tokens,
    )
    try:
        return generate_structured(backend, request, VisualAnalysis, budget)
    except StructuredOutputError as error:
        return UNREADABLE, error.responses
