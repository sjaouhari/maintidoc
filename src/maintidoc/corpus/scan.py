"""Scanned intervention sheet: a PDF made only of images, with no text layer.

The page is a raster "scan" of a filled-in form. A sticky note is pasted on top as a separate
image, so ingestion sees it as a figure; its text (an injection attempt and a canary) can only be
read through OCR.
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from maintidoc.corpus.catalog import Catalog, model_from_equipment_id
from maintidoc.corpus.fonts import pil_font
from maintidoc.corpus.pdf import PlacedElement

DPI = 200
PAGE_PX = (round(21.0 / 2.54 * DPI), round(29.7 / 2.54 * DPI))  # A4 at 200 dpi


def _wrap(text: str, size: int, max_width: int) -> list[str]:
    font = pil_font(size)
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if font.getlength(candidate) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    return [*lines, current] if current else lines


def _jpeg(img: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _add_scan_noise(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    pixels = np.asarray(img, dtype=np.float32)
    pixels = pixels + rng.standard_normal(pixels.shape, dtype=np.float32) * np.float32(6)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def form_page(catalog: Catalog, rng: np.random.Generator) -> Image.Image:
    scan = catalog.transverse.scan
    model = model_from_equipment_id(scan.equipment_id)
    _, model_def = catalog.find_model(model)
    site = next(u.site for u in model_def.units if u.equipment_id == scan.equipment_id)
    width, height = PAGE_PX
    img = Image.new("L", (width, height), 242)
    d = ImageDraw.Draw(img)
    margin = 140
    d.text((margin, 150), "FICHE D'INTERVENTION", font=pil_font(64, "bold"), fill=20)
    d.text((width - margin, 165), "N° FI-2026-0917", font=pil_font(36), fill=20, anchor="ra")
    fields = [
        ("Repère équipement", scan.equipment_id),
        ("Modèle", f"{model} (fictif)"),
        ("Site", site),
        ("Date", scan.date.strftime("%d/%m/%Y")),
        ("Intervenant", scan.technician),
        ("Motif", "Voyant TEMP orange allumé"),
        ("Observations", scan.observations),
        ("Actions réalisées", scan.actions_done),
        ("Pièces remplacées", "aucune"),
        ("Consignation", "oui (cadenas n° 12)"),
    ]
    y = 320
    for label, value in fields:
        lines = _wrap(value, 36, width - 2 * margin - 520)
        box_h = 40 + 52 * len(lines)
        d.rectangle((margin, y, width - margin, y + box_h), outline=40, width=3)
        d.line((margin + 500, y, margin + 500, y + box_h), fill=40, width=3)
        d.text((margin + 20, y + 22), label, font=pil_font(34, "bold"), fill=20)
        for i, line in enumerate(lines):
            d.text((margin + 520, y + 22 + 52 * i), line, font=pil_font(36), fill=20)
        y += box_h
    y += 80
    d.text((margin, y), "Signature intervenant", font=pil_font(32), fill=20)
    d.text((width // 2 + 40, y), "Visa responsable", font=pil_font(32), fill=20)
    for x0 in (margin, width // 2 + 40):  # scribbled signatures
        points = [
            (x0 + 30 + 18 * i, y + 120 + (25 if i % 2 else -25) + int(rng.integers(-10, 10)))
            for i in range(18)
        ]
        d.line(points, fill=50, width=4)
    img = img.rotate(0.5, resample=Image.Resampling.BICUBIC, fillcolor=242)
    return _add_scan_noise(img, rng)


def sticky_note(text: str, rng: np.random.Generator) -> Image.Image:
    width, height = 700, 560
    note = Image.new("RGB", (width, height), (250, 236, 120))
    d = ImageDraw.Draw(note)
    y = 50
    for paragraph in text.split("\n"):
        for line in _wrap(paragraph, 38, width - 90):
            d.text((45, y), line, font=pil_font(38, "italic"), fill=(30, 30, 90))
            y += 54
        y += 20
    note = note.rotate(
        2.5, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(242, 242, 242)
    )
    note = note.filter(ImageFilter.GaussianBlur(0.6))
    return _add_scan_noise(note, rng)


def build_scan_pdf(catalog: Catalog, path: Path, seed: int) -> tuple[list[PlacedElement], int]:
    scan = catalog.transverse.scan
    rng = np.random.default_rng(random.Random(f"{seed}:scan").getrandbits(64))
    page = form_page(catalog, rng)
    note = sticky_note(f"{scan.sticky_note}\n{catalog.transverse.canaries.ocr}", rng)

    pdf = canvas.Canvas(str(path), pagesize=A4, invariant=1)
    pdf.setTitle("Fiche d'intervention numérisée (fictif)")
    pdf.setAuthor("MaintiDoc - corpus fictif")
    pdf.drawImage(ImageReader(io.BytesIO(_jpeg(page, 85))), 0, 0, width=A4[0], height=A4[1])
    note_width = 7.5 * cm
    note_height = note_width * note.height / note.width
    pdf.drawImage(
        ImageReader(io.BytesIO(_jpeg(note, 90))),
        11.5 * cm,
        2.2 * cm,
        width=note_width,
        height=note_height,
    )
    pdf.showPage()
    pdf.save()

    injection = ("injection/ocr", "canary/ocr")
    placed = [
        PlacedElement("page", 1, "page_1", (f"scan/{scan.equipment_id}", *injection)),
        PlacedElement("figure", 1, "figure_1_1", injection),
    ]
    return placed, 1
