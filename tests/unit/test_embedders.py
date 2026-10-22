"""Tests for the fake embedders used in unit tests and CI."""

import math

from PIL import Image

from maintidoc.config import load_settings
from maintidoc.ingestion.embedders import (
    IMAGE_DIM,
    TEXT_DIM,
    FakeImageEmbedder,
    FakeTextEmbedder,
    make_embedders,
)


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_fake_text_vectors_are_deterministic_unit_vectors() -> None:
    a, b = FakeTextEmbedder().embed_texts(["Voyant TEMP orange", "Voyant TEMP orange"])
    assert a == b and len(a) == TEXT_DIM
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0)


def test_shared_words_mean_closer_vectors() -> None:
    query, related, unrelated = FakeTextEmbedder().embed_texts(
        [
            "voyant TEMP orange PC-200",
            "Alarme A01 voyant TEMP orange allumé",
            "Vidange de l'huile du compresseur",
        ]
    )
    assert cosine(query, related) > cosine(query, unrelated)


def test_fake_image_vectors() -> None:
    embedder = FakeImageEmbedder()
    red, blue = embedder.embed_images(
        [Image.new("RGB", (64, 48), "red"), Image.new("RGB", (64, 48), "blue")]
    )
    assert len(red) == IMAGE_DIM and red != blue
    assert len(embedder.embed_texts(["panneau"])[0]) == IMAGE_DIM


def test_fake_setting_selects_the_fakes() -> None:
    text, image = make_embedders(load_settings(environ={"EMBEDDER": "fake"}))
    assert isinstance(text, FakeTextEmbedder) and isinstance(image, FakeImageEmbedder)
