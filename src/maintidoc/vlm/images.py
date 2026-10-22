"""Image checks: format sniffed from the bytes, size limits, resize to the configured bounds."""

from __future__ import annotations

import io
import math
from typing import Literal

from PIL import Image

from maintidoc.config import VLMSettings

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
MAX_DECODED_PIXELS = 40_000_000  # refuse decompression bombs before decoding them


class ImageRejectedError(ValueError):
    """The uploaded file is not an acceptable image (message shown to the user, in French)."""


def sniff_format(data: bytes) -> Literal["PNG", "JPEG"] | None:
    """The real format, from the first bytes: the file name and the declared type are ignored."""
    if data.startswith(PNG_MAGIC):
        return "PNG"
    if data.startswith(JPEG_MAGIC):
        return "JPEG"
    return None


def fit_image(image: Image.Image, limits: VLMSettings) -> Image.Image:
    """Downscale so the longest side and the pixel count stay within the limits."""
    width, height = image.size
    scale = min(
        1.0,
        limits.max_image_side_px / max(width, height),
        math.sqrt(limits.max_pixels / (width * height)),
    )
    if scale < 1.0:
        image = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.LANCZOS
        )
    return image


def load_image(data: bytes, limits: VLMSettings) -> Image.Image:
    if len(data) > limits.max_upload_bytes:
        raise ImageRejectedError(
            f"Image trop volumineuse (maximum {limits.max_upload_bytes // (1024 * 1024)} Mo)."
        )
    fmt = sniff_format(data)
    if fmt is None or fmt not in limits.allowed_image_formats:
        raise ImageRejectedError(
            "Format non accepté : seules les images PNG et JPEG sont acceptées."
        )
    try:
        with Image.open(io.BytesIO(data)) as probe:
            if probe.width * probe.height > MAX_DECODED_PIXELS:
                raise ImageRejectedError("Image trop grande.")
            probe.verify()  # detects truncated or corrupted files
        image = Image.open(io.BytesIO(data))
        image.load()
    except ImageRejectedError:
        raise
    except Exception as error:
        raise ImageRejectedError("Image illisible ou endommagée.") from error
    if image.format != fmt:
        raise ImageRejectedError("Le contenu du fichier ne correspond pas à son format.")
    return fit_image(image.convert("RGB"), limits)


def to_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
