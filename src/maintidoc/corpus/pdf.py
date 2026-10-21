"""PDF builder for the synthetic corpus (reportlab platypus).

A document is a list of blocks: sections (heading + paragraphs), tables and figures. Each block
starts with an invisible, zero-height `Anchor` that records the page where the block is drawn.
From these records we derive the element ids that ingestion will produce (para_{page}_{n},
table_{page}_{n}, figure_{page}_{n}) and therefore the ground-truth manifest.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    Flowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from maintidoc.corpus.drawings import png_bytes
from maintidoc.corpus.fonts import PDF_FONTS, register_pdf_fonts

ElementKind = Literal["para", "table", "figure", "page"]
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 2.2 * cm
TEXT_WIDTH = PAGE_WIDTH - 2 * MARGIN


@dataclass(frozen=True)
class Section:
    heading: str
    paragraphs: list[str]
    facts: tuple[str, ...] = ()


@dataclass(frozen=True)
class TableBlock:
    caption: str
    header: list[str]
    rows: list[list[str]]
    col_widths_cm: list[float]
    facts: tuple[str, ...] = ()


@dataclass(frozen=True)
class FigureBlock:
    image: PILImage.Image
    caption: str
    width_cm: float = 15.0
    facts: tuple[str, ...] = ()


Block = Section | TableBlock | FigureBlock


@dataclass(frozen=True)
class DocumentSpec:
    document_id: str
    version: str
    title: str
    doc_type: str
    status: Literal["current", "superseded"]
    family: Literal["pompes", "compresseurs", "general"]
    models: list[str]
    access_groups: list[str]
    header_lines: list[str]
    blocks: list[Block]
    header_facts: tuple[str, ...] = ()

    @property
    def filename(self) -> str:
        return f"{self.document_id}_v{self.version}.pdf"


@dataclass(frozen=True)
class PlacedElement:
    """Where a block ended up: its page and the element id ingestion will give it."""

    kind: ElementKind
    page: int
    element_id: str
    facts: tuple[str, ...]


@dataclass
class _Recorder:
    records: list[tuple[ElementKind, tuple[str, ...], int]] = field(default_factory=list)


class Anchor(Flowable):
    """Zero-size flowable that records the page it is drawn on."""

    def __init__(self, recorder: _Recorder, kind: ElementKind, facts: tuple[str, ...]) -> None:
        super().__init__()
        self.recorder, self.kind, self.facts = recorder, kind, facts
        self.width = self.height = 0

    def wrap(self, avail_width: float, avail_height: float) -> tuple[float, float]:
        return 0, 0

    def draw(self) -> None:
        self.recorder.records.append((self.kind, self.facts, self.canv.getPageNumber()))


def _styles() -> dict[str, ParagraphStyle]:
    register_pdf_fonts()
    regular, bold, italic = PDF_FONTS["regular"], PDF_FONTS["bold"], PDF_FONTS["italic"]
    return {
        "title": ParagraphStyle("title", fontName=bold, fontSize=17, leading=22, spaceAfter=6),
        "heading": ParagraphStyle(
            "heading", fontName=bold, fontSize=12, leading=16, spaceBefore=10, spaceAfter=4
        ),
        "body": ParagraphStyle("body", fontName=regular, fontSize=10, leading=14, spaceAfter=4),
        "caption": ParagraphStyle(
            "caption", fontName=italic, fontSize=9, leading=12, spaceBefore=4, spaceAfter=10
        ),
        "cell": ParagraphStyle("cell", fontName=regular, fontSize=8.5, leading=11),
        "cell_head": ParagraphStyle("cell_head", fontName=bold, fontSize=8.5, leading=11),
    }


def french_typography(text: str) -> str:
    """Non-breaking spaces where French typography needs them, so lines never break inside
    "2 000 h", "80 °C" or "« texte »", nor before ":" ";" "?" "!"."""
    nbsp = "\u00a0"
    text = re.sub(r"(\d) (?=\d{3}(?!\d))", rf"\1{nbsp}", text)
    text = re.sub(r"(\d) (?=[^\W\d_]|[°%µ])", rf"\1{nbsp}", text)
    text = text.replace("« ", f"«{nbsp}").replace(" »", f"{nbsp}»")
    return re.sub(r" ([:;?!])", rf"{nbsp}\1", text)


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(french_typography(text)), style)


def _section(
    block: Section, styles: dict[str, ParagraphStyle], recorder: _Recorder, title: bool = False
) -> Flowable:
    parts: list[Any] = [Anchor(recorder, "para", block.facts)]
    parts.append(_p(block.heading, styles["title" if title else "heading"]))
    parts += [_p(text, styles["body"]) for text in block.paragraphs]
    return KeepTogether(parts)


def _table(block: TableBlock, styles: dict[str, ParagraphStyle], recorder: _Recorder) -> Flowable:
    data = [[_p(h, styles["cell_head"]) for h in block.header]]
    data += [[_p(cell, styles["cell"]) for cell in row] for row in block.rows]
    table = Table(data, colWidths=[w * cm for w in block.col_widths_cm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9dee5")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    caption = _p(block.caption, styles["caption"])
    return KeepTogether([Anchor(recorder, "table", block.facts), caption, table, Spacer(1, 8)])


def _figure(block: FigureBlock, styles: dict[str, ParagraphStyle], recorder: _Recorder) -> Flowable:
    width = block.width_cm * cm
    height = width * block.image.height / block.image.width
    image = Image(io.BytesIO(png_bytes(block.image)), width=width, height=height)
    return KeepTogether(
        [Anchor(recorder, "figure", block.facts), image, _p(block.caption, styles["caption"])]
    )


def _decorate(spec: DocumentSpec) -> Any:
    """Running header and footer (ingestion ignores these margins)."""
    status = " – VERSION REMPLACÉE" if spec.status == "superseded" else ""

    def draw(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont(PDF_FONTS["regular"], 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(
            MARGIN,
            PAGE_HEIGHT - 1.2 * cm,
            f"{spec.title} – {spec.document_id} v{spec.version}{status}",
        )
        canvas.drawString(MARGIN, 1.1 * cm, "Document fictif généré pour le projet MaintiDoc")
        canvas.drawRightString(PAGE_WIDTH - MARGIN, 1.1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    return draw


def build_pdf(spec: DocumentSpec, path: Path) -> tuple[list[PlacedElement], int]:
    """Write the PDF and return the placed elements and the page count."""
    styles = _styles()
    recorder = _Recorder()
    header = Section(spec.title, spec.header_lines, spec.header_facts)
    story: list[Any] = [_section(header, styles, recorder, title=True)]
    for block in spec.blocks:
        if isinstance(block, Section):
            story.append(_section(block, styles, recorder))
        elif isinstance(block, TableBlock):
            story.append(_table(block, styles, recorder))
        else:
            story.append(_figure(block, styles, recorder))

    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=2.4 * cm,
        bottomMargin=2.2 * cm,
        title=spec.title,
        author="MaintiDoc - corpus fictif",
        subject=f"{spec.document_id} v{spec.version}",
        creator="maintidoc.corpus",
        invariant=1,  # reproducible output: fixed dates and ids
    )
    decorate = _decorate(spec)
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    return number_elements(recorder.records), doc.page


def number_elements(records: list[tuple[ElementKind, tuple[str, ...], int]]) -> list[PlacedElement]:
    """Turn (kind, facts, page) records, in drawing order, into element ids."""
    counters: dict[tuple[ElementKind, int], int] = {}
    placed = []
    for kind, facts, page in records:
        counters[(kind, page)] = counters.get((kind, page), 0) + 1
        placed.append(PlacedElement(kind, page, f"{kind}_{page}_{counters[(kind, page)]}", facts))
    return placed
