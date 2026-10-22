"""Structured outputs: extract the JSON, validate it with Pydantic, one repair retry at most.

Both the first call and the repair call are counted in the request budget (brief §9).
"""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from maintidoc.agent.budgets import RequestBudget
from maintidoc.vlm.base import VLMBackend, VLMRequest, VLMResponse

T = TypeVar("T", bound=BaseModel)
_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)

REPAIR_INSTRUCTIONS = (
    "Ta réponse précédente n'est pas un JSON valide pour le schéma attendu.\n"
    "Erreur : {error}\n"
    "Réponds uniquement avec le JSON corrigé, sans aucun texte autour.\n"
    "<<<SORTIE_PRECEDENTE>>>\n{output}\n<<<FIN_SORTIE_PRECEDENTE>>>"
)


class StructuredOutputError(Exception):
    def __init__(self, message: str, responses: list[VLMResponse]) -> None:
        super().__init__(message)
        self.responses = responses


def extract_json(text: str) -> Any:
    """The first JSON object in the text (code fences and surrounding prose are ignored)."""
    cleaned = _FENCE_RE.sub("", text)
    start = cleaned.find("{")
    if start == -1:
        raise ValueError("no JSON object in the output")
    value, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    if not isinstance(value, dict):
        raise ValueError("the JSON value is not an object")
    return value


def _parse(text: str, schema: type[T]) -> T:
    return schema.model_validate(extract_json(text))


def generate_structured(
    backend: VLMBackend, request: VLMRequest, schema: type[T], budget: RequestBudget
) -> tuple[T, list[VLMResponse]]:
    budget.consume_model_call()
    first = backend.generate(request)
    try:
        return _parse(first.text, schema), [first]
    except (ValueError, ValidationError) as error:
        repair = VLMRequest(
            purpose=f"{request.purpose}:repair",
            system=request.system,
            user=REPAIR_INSTRUCTIONS.format(error=str(error)[:800], output=first.text[:4000]),
            images=[],  # the repair only fixes the format: no need to send the images again
            max_new_tokens=request.max_new_tokens,
        )
        budget.consume_model_call()
        second = backend.generate(repair)
        try:
            return _parse(second.text, schema), [first, second]
        except (ValueError, ValidationError) as final_error:
            raise StructuredOutputError(
                f"invalid output after one repair: {final_error}", [first, second]
            ) from final_error
