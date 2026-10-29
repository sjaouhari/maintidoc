"""Split a PDF into elements: pages, paragraph sections, tables and figures (PyMuPDF).

Rules (DECISIONS D-016), applied page by page:
- the running header and footer (top and bottom margins) are ignored;
- a bold line of at least 11.5 pt starts a section; following lines join it (`para_{page}_{n}`);
- tables come from `find_tables()` and are serialized to Markdown (`table_{page}_{n}`), with the
  "Tableau n – ..." caption just above them;
- embedded images are figures (`figure_{page}_{n}`), with the "Figure n – ..." caption just below
  them and the text that OCR reads inside them; an image covering most of the page is a scan
  background, not a figure;
- a page with fewer than `ocr_min_chars` characters of text is a scan: its text comes from OCR
  and its elements are marked `source="ocr"`.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import pymupdf
from PIL import Image

from maintidoc.config import IngestionSettings
from maintidoc.schemas import ElementType

CAPTION_RE = re.compile(r"^(Tableau|Figure)\s+\d+\s*[–-]")
HEADING_MIN_SIZE = 11.5


class OcrEngine(Protocol):
    def image_to_text(self, image: Image.Image) -> str: ...

    def image_to_blocks(self, image: Image.Image) -> list[str]: ...


@dataclass(frozen=True)
class ExtractionSettings:
    ocr_min_chars: int = 50
    ocr_dpi: int = 300
    page_dpi: int = 110
    figure_dpi: int = 150
    margin_pt: float = 55.0
    background_ratio: float = 0.8  # share of the page above which an image is a scan background
    render_images: bool = True  # False skips page and figure images (fast tests)

    @classmethod
    def from_settings(cls, ing: IngestionSettings) -> ExtractionSettings:
        return cls(
            ocr_min_chars=ing.ocr_min_chars,
            ocr_dpi=ing.ocr_dpi,
            page_dpi=ing.page_dpi,
            figure_dpi=ing.figure_dpi,
            margin_pt=ing.margin_pt,
        )


@dataclass(frozen=True)
class ExtractedElement:
    element_id: str
    element_type: ElementType
    page: int
    title: str
    text: str
    source: Literal["native", "ocr"]
    image_png: bytes | None = None


@dataclass
class _Line:
    text: str
    bbox: tuple[float, float, float, float]
    bold: bool
    italic: bool
    size: float


@dataclass
class _Section:
    title: str
    body: list[str]


def _png(pix: pymupdf.Pixmap) -> bytes:
    data: bytes = pix.tobytes("png")
    return data


def _to_pil(pix: pymupdf.Pixmap) -> Image.Image:
    return Image.open(io.BytesIO(_png(pix))).convert("RGB")


def _lines(page: pymupdf.Page, clip: pymupdf.Rect) -> list[_Line]:
    """Text lines of the page body, top to bottom, with their font style."""
    lines = []
    data: dict[str, Any] = page.get_text("dict", clip=clip)
    for block in data["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in line["spans"]).strip()
            fonts = [s["font"] for s in spans]
            lines.append(
                _Line(
                    text=" ".join(text.split()),
                    bbox=tuple(line["bbox"]),
                    bold=all("Bold" in f for f in fonts),
                    italic=all("Oblique" in f or "Italic" in f for f in fonts),
                    size=max(s["size"] for s in spans),
                )
            )
    return sorted(lines, key=lambda line: (round(line.bbox[1], 1), line.bbox[0]))


def _inside(bbox: tuple[float, float, float, float], rect: pymupdf.Rect) -> bool:
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return bool(rect.x0 <= cx <= rect.x1 and rect.y0 <= cy <= rect.y1)


def table_rows(page: pymupdf.Page, table: Any) -> list[list[str | None]]:
    """Cell texts read with the regular text extractor, clipped to each cell.

    `Table.extract()` drops spaces between words in our PDFs; clipping keeps them.
    """
    rows: list[list[str | None]] = []
    for row in table.rows:
        cells = []
        for bbox in row.cells:
            cells.append(None if bbox is None else page.get_text("text", clip=pymupdf.Rect(bbox)))
        rows.append(cells)
    return rows


def table_to_markdown(rows: list[list[str | None]]) -> str:
    def clean(cell: str | None) -> str:
        return " ".join((cell or "").split()).replace("|", "/")

    if not rows:
        return ""
    header = [clean(c) for c in rows[0]]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(clean(c) for c in row) + " |" for row in rows[1:]]
    return "\n".join(lines)


def _figures(page: pymupdf.Page, settings: ExtractionSettings) -> list[pymupdf.Rect]:
    """Bounding boxes of the figures, top to bottom (scan backgrounds excluded)."""
    page_area = page.rect.width * page.rect.height
    rects = []
    for info in page.get_image_info():
        rect = pymupdf.Rect(info["bbox"])
        if rect.width * rect.height < settings.background_ratio * page_area:
            rects.append(rect)
    return sorted(rects, key=lambda r: (round(r.y0, 1), r.x0))


def _figure_text(
    page: pymupdf.Page, rect: pymupdf.Rect, settings: ExtractionSettings, ocr: OcrEngine
) -> tuple[str, bytes | None]:
    image = None
    if settings.render_images:
        image = _png(page.get_pixmap(clip=rect, dpi=settings.figure_dpi))
    text = ocr.image_to_text(_to_pil(page.get_pixmap(clip=rect, dpi=settings.ocr_dpi)))
    return " ".join(text.split()), image


def extract_page(
    page: pymupdf.Page, settings: ExtractionSettings, ocr: OcrEngine
) -> list[ExtractedElement]:
    n = page.number + 1
    body = pymupdf.Rect(
        0, settings.margin_pt, page.rect.width, page.rect.height - settings.margin_pt
    )
    page_image = _png(page.get_pixmap(dpi=settings.page_dpi)) if settings.render_images else None
    native_text = page.get_text("text", clip=body).strip()
    scanned = len(native_text) < settings.ocr_min_chars
    source: Literal["native", "ocr"] = "ocr" if scanned else "native"
    elements: list[ExtractedElement] = []

    if scanned:
        blocks = ocr.image_to_blocks(_to_pil(page.get_pixmap(dpi=settings.ocr_dpi)))
        for i, block in enumerate(blocks, start=1):
            title = block.splitlines()[0][:120] if block else ""
            elements.append(ExtractedElement(f"para_{n}_{i}", "paragraph", n, title, block, "ocr"))
        page_text = "\n".join(blocks)
        figure_captions: dict[int, str] = {}
        table_rects: list[pymupdf.Rect] = []
    else:
        # Ruled tables: line detection is enough, the (slower) layout model is not needed.
        tables = page.find_tables(use_layout=False).tables
        table_rects = [pymupdf.Rect(t.bbox) for t in tables]
        figure_rects = _figures(page, settings)
        sections: list[_Section] = []
        table_captions: dict[int, str] = {}
        figure_captions = {}
        caption: dict[str, Any] | None = None  # caption being read (it may wrap)
        last_heading_y: float | None = None
        for line in _lines(page, body):
            if any(_inside(line.bbox, r) for r in table_rects):
                continue
            if line.italic and CAPTION_RE.match(line.text):
                caption = {"text": line.text, "bbox": list(line.bbox)}
                _attach_caption(caption, table_rects, figure_rects, table_captions, figure_captions)
                continue
            if caption is not None and line.italic and line.bbox[1] - caption["bbox"][3] < 4:
                caption["text"] += " " + line.text
                caption["bbox"][3] = line.bbox[3]
                _attach_caption(caption, table_rects, figure_rects, table_captions, figure_captions)
                continue
            caption = None
            if line.bold and line.size >= HEADING_MIN_SIZE:
                # A heading on two lines: a second bold line right under a heading without body.
                close_to_heading = (
                    last_heading_y is not None and line.bbox[1] - last_heading_y < line.size * 2
                )
                if sections and not sections[-1].body and close_to_heading:
                    sections[-1].title += " " + line.text  # heading on two lines
                else:
                    sections.append(_Section(line.text, []))
                last_heading_y = line.bbox[3]
                continue
            if not sections:
                sections.append(_Section("", []))  # text continuing from the previous page
            sections[-1].body.append(line.text)

        for i, section in enumerate(sections, start=1):
            text = "\n".join([section.title, *section.body]).strip()
            elements.append(
                ExtractedElement(f"para_{n}_{i}", "paragraph", n, section.title, text, "native")
            )
        for i, table in enumerate(tables, start=1):
            title = table_captions.get(i - 1, f"Tableau page {n}")
            markdown = table_to_markdown(table_rows(page, table))
            elements.append(
                ExtractedElement(
                    f"table_{n}_{i}", "table", n, title, f"{title}\n{markdown}", "native"
                )
            )
        page_text = native_text

    for i, rect in enumerate(_figures(page, settings), start=1):
        title = figure_captions.get(i - 1, f"Figure page {n}")
        ocr_text, image = _figure_text(page, rect, settings, ocr)
        text = "\n".join(t for t in (figure_captions.get(i - 1, ""), ocr_text) if t)
        elements.append(
            ExtractedElement(f"figure_{n}_{i}", "figure", n, title, text, source, image)
        )

    elements.append(
        ExtractedElement(f"page_{n}", "page", n, f"Page {n}", page_text, source, page_image)
    )
    return elements


def _attach_caption(
    caption: dict[str, Any],
    tables: list[pymupdf.Rect],
    figures: list[pymupdf.Rect],
    table_captions: dict[int, str],
    figure_captions: dict[int, str],
) -> None:
    """A table caption sits just above its table; a figure caption just below its figure."""
    y0, y1 = caption["bbox"][1], caption["bbox"][3]
    if caption["text"].startswith("Tableau"):
        below = [(r.y0 - y1, i) for i, r in enumerate(tables) if r.y0 >= y1 - 3]
        if below:
            table_captions[min(below)[1]] = caption["text"]
    else:
        above = [(y0 - r.y1, i) for i, r in enumerate(figures) if r.y1 <= y0 + 3]
        if above:
            figure_captions[min(above)[1]] = caption["text"]


def extract_document(
    path: Path, settings: ExtractionSettings, ocr: OcrEngine
) -> list[ExtractedElement]:
    with pymupdf.open(path) as doc:
        return [element for page in doc for element in extract_page(page, settings, ocr)]
