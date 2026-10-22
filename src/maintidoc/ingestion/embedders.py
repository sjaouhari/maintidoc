"""Embedding models: the real ones (sentence-transformers) and deterministic fakes.

The fakes need no download (unit tests, CI, `EMBEDDER=fake`). They are not random: the text
fake uses the hashing trick, so texts sharing words get similar vectors and retrieval tests
remain meaningful. Real models are imported lazily: they need the optional `ml` extra.
"""

from __future__ import annotations

import math
import re
import zlib
from typing import Any, Protocol

from PIL import Image

from maintidoc.config import ModelRef, Settings
from maintidoc.text import normalize_for_match

TEXT_DIM = 1024  # BGE-M3 dense vectors
IMAGE_DIM = 512  # CLIP ViT-B/32 space, shared by images and multilingual text
_WORD_RE = re.compile(r"\w+")


class TextEmbedder(Protocol):
    name: str
    dim: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class ImageEmbedder(Protocol):
    """CLIP: images and texts in the same space (text -> figure search, P4)."""

    name: str
    dim: int

    def embed_images(self, images: list[Image.Image]) -> list[list[float]]: ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def hashed_words(text: str, dim: int) -> list[float]:
    """Hashing trick: every word adds 1 to the dimension picked by its CRC32."""
    vector = [0.0] * dim
    for word in _WORD_RE.findall(normalize_for_match(text)):
        vector[zlib.crc32(word.encode()) % dim] += 1.0
    return _unit(vector)


class FakeTextEmbedder:
    def __init__(self, dim: int = TEXT_DIM) -> None:
        self.dim, self.name = dim, f"fake-text-{dim}"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [hashed_words(t, self.dim) for t in texts]


class FakeImageEmbedder:
    """Images: colors of a 16 x 10 thumbnail. Texts: hashed words (no shared meaning)."""

    def __init__(self, dim: int = IMAGE_DIM) -> None:
        self.dim, self.name = dim, f"fake-clip-{dim}"

    def embed_images(self, images: list[Image.Image]) -> list[list[float]]:
        vectors = []
        for image in images:
            pixels = image.convert("RGB").resize((16, 10)).tobytes()
            values = [b / 255 for b in pixels][: self.dim]
            vectors.append(_unit(values + [0.0] * (self.dim - len(values))))
        return vectors

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [hashed_words(t, self.dim) for t in texts]


def _encode(model: Any, inputs: list[Any], batch_size: int) -> list[list[float]]:
    vectors = model.encode(
        inputs, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True
    )
    result: list[list[float]] = vectors.tolist()
    return result


class SentenceTransformerTextEmbedder:
    def __init__(self, ref: ModelRef, batch_size: int = 16) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(ref.id, revision=ref.revision, device="cpu")
        self.dim = int(self._model.get_embedding_dimension())
        self.name, self.batch_size = f"{ref.id}@{ref.revision}", batch_size

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return _encode(self._model, texts, self.batch_size)


class ClipEmbedder:
    """CLIP image encoder + its multilingual text encoder (French queries), same 512-d space."""

    def __init__(self, image_ref: ModelRef, text_ref: ModelRef, batch_size: int = 16) -> None:
        from sentence_transformers import SentenceTransformer

        self._image_model = SentenceTransformer(
            image_ref.id, revision=image_ref.revision, device="cpu"
        )
        self._text_model = SentenceTransformer(
            text_ref.id, revision=text_ref.revision, device="cpu"
        )
        self.dim = int(self._image_model.get_embedding_dimension())
        self.name = f"{image_ref.id}@{image_ref.revision}+{text_ref.id}@{text_ref.revision}"
        self.batch_size = batch_size

    def embed_images(self, images: list[Image.Image]) -> list[list[float]]:
        return _encode(self._image_model, [i.convert("RGB") for i in images], self.batch_size)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return _encode(self._text_model, texts, self.batch_size)


def make_embedders(settings: Settings) -> tuple[TextEmbedder, ImageEmbedder]:
    if settings.embedder == "fake":
        return FakeTextEmbedder(), FakeImageEmbedder()
    models = settings.models
    return SentenceTransformerTextEmbedder(models.text_embedder), ClipEmbedder(
        models.clip_image, models.clip_text
    )
