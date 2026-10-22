"""P5: image limits, structured output with one repair, mock backend (no GPU, no network)."""

import io
import json

import pytest
from PIL import Image

from maintidoc.agent.budgets import BudgetExceededError, RequestBudget
from maintidoc.config import load_settings
from maintidoc.schemas import VisualAnalysis
from maintidoc.vlm.base import VLMLimitError, VLMRequest, check_request
from maintidoc.vlm.images import ImageRejectedError, fit_image, load_image, sniff_format
from maintidoc.vlm.mock import MockBackend
from maintidoc.vlm.structured import StructuredOutputError, extract_json, generate_structured

SETTINGS = load_settings(environ={})
LIMITS = SETTINGS.vlm
VALID = json.dumps(
    {
        "image_quality": "bonne",
        "equipment_identified": True,
        "equipment_model": "PC-200",
        "equipment_id": "EQ-PC200-01",
        "nameplate_readable": True,
        "indicators": [{"label": "TEMP", "color": "orange", "state": "allumé"}],
        "notes": "",
    }
)


def image_bytes(fmt: str, size: tuple[int, int] = (64, 48)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 120, 40)).save(buffer, format=fmt)
    return buffer.getvalue()


def request(purpose: str = "visual_analysis", images: int = 0, **kw: object) -> VLMRequest:
    return VLMRequest(
        purpose=purpose, system="s", user="u", images=[Image.new("RGB", (32, 32))] * images, **kw
    )  # type: ignore[arg-type]


# --- images -----------------------------------------------------------------------------------


def test_format_is_sniffed_from_the_bytes() -> None:
    assert sniff_format(image_bytes("PNG")) == "PNG"
    assert sniff_format(image_bytes("JPEG")) == "JPEG"
    assert sniff_format(image_bytes("GIF")) is None
    assert sniff_format(b"%PDF-1.7 ...") is None


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (image_bytes("GIF"), "Format non accepté"),
        (b"\x89PNG\r\n\x1a\n" + b"garbage" * 20, "illisible"),
        (b"%PDF-1.7 fake", "Format non accepté"),
        (b"\x89PNG\r\n\x1a\n" + b"0" * (5 * 1024 * 1024 + 1), "trop volumineuse"),
    ],
    ids=[
        "gif",
        "corrupted-png",
        "pdf",
        "over-5-mb",
    ],  # short ids: the data would not fit in an env var
)
def test_bad_uploads_are_rejected(data: bytes, message: str) -> None:
    with pytest.raises(ImageRejectedError, match=message):
        load_image(data, LIMITS)


def test_large_images_are_downscaled() -> None:
    image = load_image(image_bytes("JPEG", (3000, 2000)), LIMITS)
    assert max(image.size) <= LIMITS.max_image_side_px
    assert image.width * image.height <= LIMITS.max_pixels
    assert image.mode == "RGB"
    small = Image.new("RGB", (100, 80))
    assert fit_image(small, LIMITS).size == (100, 80)


def test_request_limits() -> None:
    check_request(request(images=3), LIMITS)
    with pytest.raises(VLMLimitError, match="images"):
        check_request(request(images=4), LIMITS)
    with pytest.raises(VLMLimitError, match="max_new_tokens"):
        check_request(request(max_new_tokens=LIMITS.max_new_tokens + 1), LIMITS)
    with pytest.raises(VLMLimitError, match="image side"):
        check_request(VLMRequest("v", "s", "u", images=[Image.new("RGB", (2000, 10))]), LIMITS)
    with pytest.raises(VLMLimitError, match="characters"):
        check_request(VLMRequest("v", "s", "x" * (LIMITS.max_context_chars + 1)), LIMITS)


# --- structured outputs -----------------------------------------------------------------------


def test_extract_json_ignores_fences_and_prose() -> None:
    assert extract_json('Voici :\n```json\n{"a": {"b": 1}}\n```\nFin.') == {"a": {"b": 1}}
    with pytest.raises(ValueError):
        extract_json("pas de JSON ici")


def test_valid_output_uses_one_call() -> None:
    backend = MockBackend({"visual_analysis": [VALID]})
    budget = RequestBudget.from_settings(SETTINGS.budgets)
    result, responses = generate_structured(backend, request(), VisualAnalysis, budget)
    assert result.equipment_id == "EQ-PC200-01" and len(responses) == 1 and budget.model_calls == 1


def test_invalid_output_is_repaired_once_and_counted() -> None:
    backend = MockBackend(
        {"visual_analysis": ['{"image_quality": "excellente"}'], "visual_analysis:repair": [VALID]}
    )
    budget = RequestBudget.from_settings(SETTINGS.budgets)
    result, responses = generate_structured(backend, request(images=1), VisualAnalysis, budget)
    assert result.nameplate_readable and len(responses) == 2 and budget.model_calls == 2
    repair = backend.calls[1]
    assert repair.purpose == "visual_analysis:repair" and repair.images == []
    assert "excellente" in repair.user


def test_second_failure_raises() -> None:
    backend = MockBackend({"visual_analysis": ["nope"], "visual_analysis:repair": ["still nope"]})
    with pytest.raises(StructuredOutputError):
        generate_structured(
            backend, request(), VisualAnalysis, RequestBudget.from_settings(SETTINGS.budgets)
        )


def test_repair_is_refused_when_the_budget_is_spent() -> None:
    backend = MockBackend({"visual_analysis": ["nope"]})
    budget = RequestBudget.from_settings(SETTINGS.budgets)
    budget.model_calls = budget.max_model_calls - 1  # one call left: no room for the repair
    with pytest.raises(BudgetExceededError, match="model_calls"):
        generate_structured(backend, request(), VisualAnalysis, budget)
    assert len(backend.calls) == 1


# --- mock -------------------------------------------------------------------------------------


def test_mock_scripts_then_defaults() -> None:
    backend = MockBackend({"answer": ["premier", "second"]})
    texts = [backend.generate(request("answer")).text for _ in range(3)]
    assert texts[:2] == ["premier", "second"]
    assert json.loads(texts[2])["status"] == "insufficient_evidence"
    assert VisualAnalysis.model_validate_json(backend.generate(request("visual_analysis")).text)


def test_mock_applies_the_limits() -> None:
    with pytest.raises(VLMLimitError):
        MockBackend(limits=LIMITS).generate(request(images=4))
