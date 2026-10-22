"""The VLM backend interface shared by the mock, transformers and remote backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from PIL import Image

from maintidoc.config import VLMSettings


class VLMLimitError(ValueError):
    """A request breaks the limits of the settings (images, tokens, context)."""


@dataclass(frozen=True)
class VLMRequest:
    purpose: str  # prompt id ("visual_analysis", "answer"...), used for logs and mock fixtures
    system: str
    user: str
    images: list[Image.Image] = field(default_factory=list)
    max_new_tokens: int = 512


@dataclass(frozen=True)
class VLMResponse:
    text: str
    model_id: str
    model_revision: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    gpu_seconds: float | None = None  # reported by the server; feeds the daily GPU cap


class VLMBackend(Protocol):
    model_id: str
    model_revision: str

    def generate(self, request: VLMRequest) -> VLMResponse: ...


def check_request(request: VLMRequest, limits: VLMSettings) -> None:
    """Refuse a request that breaks the limits (every backend calls this first)."""
    if len(request.images) > limits.max_images_per_call:
        raise VLMLimitError(f"at most {limits.max_images_per_call} images per call")
    for image in request.images:
        if max(image.size) > limits.max_image_side_px:
            raise VLMLimitError(f"image side over {limits.max_image_side_px} px")
    if request.max_new_tokens > limits.max_new_tokens:
        raise VLMLimitError(f"max_new_tokens over {limits.max_new_tokens}")
    if len(request.user) > limits.max_context_chars:
        raise VLMLimitError(f"prompt over {limits.max_context_chars} characters")
