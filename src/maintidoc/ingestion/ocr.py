"""OCR engines: Tesseract (French) for real ingestion, and a no-op engine for tests without it."""

from __future__ import annotations

import shutil
from collections import defaultdict

from PIL import Image


class NoOcr:
    """Used when Tesseract is not installed: OCR returns nothing (unit tests, local runs)."""

    def image_to_text(self, image: Image.Image) -> str:
        return ""

    def image_to_blocks(self, image: Image.Image) -> list[str]:
        return []


class TesseractOcr:
    def __init__(self, lang: str = "fra", dpi: int = 300) -> None:
        import pytesseract  # imported here so the package works without the binary

        self._tess = pytesseract
        self.lang, self.config = lang, f"--dpi {dpi}"

    def image_to_text(self, image: Image.Image) -> str:
        text: str = self._tess.image_to_string(image, lang=self.lang, config=self.config)
        return text.strip()

    def image_to_blocks(self, image: Image.Image) -> list[str]:
        """Text blocks in reading order, each with its line breaks."""
        data = self._tess.image_to_data(
            image, lang=self.lang, config=self.config, output_type=self._tess.Output.DICT
        )
        lines: dict[tuple[int, int, int], list[str]] = defaultdict(list)
        for i, word in enumerate(data["text"]):
            if word.strip():
                key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
                lines[key].append(word)
        blocks: dict[int, list[str]] = defaultdict(list)
        for (block, _, _), words in sorted(lines.items()):
            blocks[block].append(" ".join(words))
        return ["\n".join(block_lines) for _, block_lines in sorted(blocks.items())]


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def make_ocr(lang: str, dpi: int) -> TesseractOcr | NoOcr:
    return TesseractOcr(lang, dpi) if tesseract_available() else NoOcr()
