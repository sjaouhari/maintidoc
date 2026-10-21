"""Fonts for the corpus: the DejaVu files bundled with matplotlib.

Using the same font file on every OS keeps the generated PDFs and images reproducible, and
DejaVu covers every French character (é, œ, °, ³, «, »).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import matplotlib
from PIL import ImageFont
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

FontStyle = Literal["regular", "bold", "italic", "bolditalic", "mono"]

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT_FILES: dict[FontStyle, str] = {
    "regular": "DejaVuSans.ttf",
    "bold": "DejaVuSans-Bold.ttf",
    "italic": "DejaVuSans-Oblique.ttf",
    "bolditalic": "DejaVuSans-BoldOblique.ttf",
    "mono": "DejaVuSansMono.ttf",
}
# Names under which the fonts are registered in reportlab.
PDF_FONTS: dict[FontStyle, str] = {
    "regular": "DejaVu",
    "bold": "DejaVu-Bold",
    "italic": "DejaVu-Oblique",
    "bolditalic": "DejaVu-BoldOblique",
    "mono": "DejaVuMono",
}


def font_path(style: FontStyle = "regular") -> Path:
    return FONT_DIR / FONT_FILES[style]


@lru_cache(maxsize=64)
def pil_font(size: int, style: FontStyle = "regular") -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_path(style)), size)


@lru_cache(maxsize=1)
def register_pdf_fonts() -> None:
    """Register the DejaVu family in reportlab (once per process)."""
    for style, name in PDF_FONTS.items():
        pdfmetrics.registerFont(TTFont(name, str(font_path(style))))
    pdfmetrics.registerFontFamily(
        PDF_FONTS["regular"],
        normal=PDF_FONTS["regular"],
        bold=PDF_FONTS["bold"],
        italic=PDF_FONTS["italic"],
        boldItalic=PDF_FONTS["bolditalic"],
    )
