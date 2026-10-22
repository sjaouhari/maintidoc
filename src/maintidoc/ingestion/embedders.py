"""Embedding models: the real ones (sentence-transformers) and deterministic fakes.

The fakes need no download (unit tests, CI, `EMBEDDER=fake`). They are not random: the text
fake uses the hashing trick, so texts sharing words get similar vectors and retrieval tests
remain meaningful. Real models need the optional `ml` extra.

Real models load on first use and `release()` frees them: the laptop has little memory, so
BGE-M3 and CLIP are never in memory at the same time during ingestion (DECISIONS D-033).
"""

from __future__ import annotations

import gc
import math
import re
import zlib
from typing import Any, Literal, Protocol

from llama_index.core.base.embeddings.base import BaseEmbedding
from PIL import Image
from pydantic import PrivateAttr

from maintidoc.config import ModelRef, Settings
from maintidoc.text import normalize_for_match

TEXT_DIM = 1024  # BGE-M3 dense vectors
IMAGE_DIM = 512  # CLIP ViT-B/32 space, shared by images and multilingual text
_WORD_RE = re.compile(r"\w+")


class TextEmbedder(Protocol):
    name: str
    dim: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def release(self) -> None:
        """Free the model memory (it is loaded again on the next call)."""
        ...


class ImageEmbedder(Protocol):
    """CLIP: images and texts in the same space (text -> figure search, P4)."""

    name: str
    dim: int

    def embed_images(self, images: list[Image.Image]) -> list[list[float]]: ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def release(self) -> None: ...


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

    def release(self) -> None:
        pass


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

    def release(self) -> None:
        pass


def _encode(model: Any, inputs: list[Any], batch_size: int) -> list[list[float]]:
    vectors = model.encode(
        inputs, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True
    )
    result: list[list[float]] = vectors.tolist()
    return result


class LazyModel:
    """A sentence-transformers model loaded on first use and freed by `release()`."""

    def __init__(self, ref: ModelRef, dim: int) -> None:
        self.ref, self.dim = ref, dim
        self._model: Any = None

    def get(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.ref.id, revision=self.ref.revision, device="cpu")
            actual = int(self._model.get_embedding_dimension())
            if actual != self.dim:
                raise ValueError(f"{self.ref.id} gives {actual} dimensions, {self.dim} expected")
        return self._model

    def release(self) -> None:
        self._model = None
        gc.collect()


class SentenceTransformerTextEmbedder:
    def __init__(self, ref: ModelRef, batch_size: int = 8) -> None:
        self._model = LazyModel(ref, TEXT_DIM)
        self.dim, self.name, self.batch_size = TEXT_DIM, f"{ref.id}@{ref.revision}", batch_size

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return _encode(self._model.get(), texts, self.batch_size)

    def release(self) -> None:
        self._model.release()


class ClipEmbedder:
    """CLIP image encoder + its multilingual text encoder (French queries), same 512-d space.

    The two encoders load separately: a text-only search never loads the image encoder.
    """

    def __init__(self, image_ref: ModelRef, text_ref: ModelRef, batch_size: int = 8) -> None:
        self._image_model = LazyModel(image_ref, IMAGE_DIM)
        self._text_model = LazyModel(text_ref, IMAGE_DIM)
        self.dim = IMAGE_DIM
        self.name = f"{image_ref.id}@{image_ref.revision}+{text_ref.id}@{text_ref.revision}"
        self.batch_size = batch_size

    def embed_images(self, images: list[Image.Image]) -> list[list[float]]:
        rgb = [i.convert("RGB") for i in images]
        return _encode(self._image_model.get(), rgb, self.batch_size)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return _encode(self._text_model.get(), texts, self.batch_size)

    def release(self) -> None:
        self._image_model.release()
        self._text_model.release()


def make_embedders(settings: Settings) -> tuple[TextEmbedder, ImageEmbedder]:
    if settings.embedder == "fake":
        return FakeTextEmbedder(), FakeImageEmbedder()
    models = settings.models
    return SentenceTransformerTextEmbedder(models.text_embedder), ClipEmbedder(
        models.clip_image, models.clip_text
    )


class _EmbedsTexts(Protocol):
    name: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class LlamaIndexEmbedding(BaseEmbedding):
    """Our embedder seen by LlamaIndex (BGE-M3, the CLIP text side, or a fake).

    Given explicitly to every LlamaIndex index, so LlamaIndex never falls back to its default
    (OpenAI) embedding model. Ingestion and search pass precomputed vectors, so it is rarely
    called.
    """

    _embedder: _EmbedsTexts = PrivateAttr()

    def __init__(self, embedder: _EmbedsTexts) -> None:
        super().__init__(model_name=embedder.name)
        self._embedder = embedder

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embedder.embed_texts([text])[0]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_text_embedding(query)


def llama_embed_models(
    text: TextEmbedder, image: ImageEmbedder
) -> dict[Literal["text", "visual"], BaseEmbedding]:
    return {"text": LlamaIndexEmbedding(text), "visual": LlamaIndexEmbedding(image)}
