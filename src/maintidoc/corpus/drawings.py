"""Figures embedded in the generated PDFs (panel diagram, curves, circuits, schematics).

All drawings are plain PIL (or matplotlib for the pump curve) so they are deterministic.
"""

from __future__ import annotations

import io
import math

import matplotlib

matplotlib.use("Agg")  # no display needed; must be set before pyplot is imported
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from maintidoc.corpus.catalog import FamilyDef, ModelDef
from maintidoc.corpus.fonts import pil_font

RGB = tuple[int, int, int]
INK: RGB = (20, 20, 20)
WHITE: RGB = (255, 255, 255)

# Lit indicator colors (also used by the photo renderer).
LIGHT_RGB: dict[str, RGB] = {
    "vert": (40, 190, 70),
    "orange": (255, 140, 0),
    "rouge": (225, 30, 30),
    "jaune": (245, 215, 30),
    "bleu": (40, 110, 230),
    "blanc": (240, 240, 240),
}


def hex_to_rgb(color: str) -> RGB:
    return (int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16))


def light_positions(model: ModelDef) -> list[tuple[str, float, float]]:
    """(label, x, y) of each indicator, in coordinates relative to the panel face (0..1)."""
    order = model.panel.order
    if model.panel.layout == "ligne":
        rows = [order]
        ys = [0.40]
    else:
        half = math.ceil(len(order) / 2)
        rows = [order[:half], order[half:]]
        ys = [0.30, 0.56]
    margin = 0.06 if is_crowded(model) else 0.12  # six lights in a row need more width
    positions = []
    for row, y in zip(rows, ys, strict=True):
        for i, label in enumerate(row):
            positions.append((label, margin + (1 - 2 * margin) * (i + 0.5) / len(row), y))
    return positions


def is_crowded(model: ModelDef) -> bool:
    """More than five indicators on a single row: labels are drawn smaller."""
    return model.panel.layout == "ligne" and len(model.panel.order) > 5


def _centered(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    size: int,
    bold: bool = False,
    fill: RGB = INK,
) -> None:
    draw.text(xy, text, font=pil_font(size, "bold" if bold else "regular"), fill=fill, anchor="mm")


def panel_diagram(family: FamilyDef, model: ModelDef) -> Image.Image:
    """Line drawing of the control panel with numbered indicators (manual and troubleshooting)."""
    width, height = 1600, 1150
    img = Image.new("RGB", (width, height), WHITE)
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 100, 60, 1500, 860
    face = tuple(min(255, c + 40) for c in hex_to_rgb(model.panel.color))
    d.rounded_rectangle((x0, y0, x1, y1), radius=30, fill=face, outline=INK, width=5)
    _centered(d, ((x0 + x1) / 2, y0 + 70), f"{family.panel_title} {model.model}", 52, bold=True)

    legend = []
    for number, (label, rx, ry) in enumerate(light_positions(model), start=1):
        cx, cy = x0 + rx * (x1 - x0), y0 + ry * (y1 - y0)
        color = LIGHT_RGB[family.indicator(label).color]
        d.ellipse((cx - 55, cy - 55, cx + 55, cy + 55), fill=color, outline=INK, width=5)
        _centered(d, (cx, cy + 95), label, 28 if is_crowded(model) else 34, bold=True)
        d.ellipse((cx + 50, cy - 105, cx + 110, cy - 45), fill=WHITE, outline=INK, width=3)
        _centered(d, (cx + 80, cy - 75), str(number), 32, bold=True)
        legend.append(f"{number} {label} ({family.indicator(label).color})")

    # Emergency stop and nameplate.
    ex, ey = x0 + 0.12 * (x1 - x0), y0 + 0.83 * (y1 - y0)
    d.ellipse((ex - 60, ey - 60, ex + 60, ey + 60), fill=(200, 20, 20), outline=INK, width=5)
    _centered(d, (ex, ey + 95), "ARRÊT D'URGENCE", 26, bold=True)
    px0, py0 = x0 + 0.55 * (x1 - x0), y0 + 0.72 * (y1 - y0)
    d.rectangle((px0, py0, x1 - 60, y1 - 40), fill=WHITE, outline=INK, width=4)
    _centered(d, ((px0 + x1 - 60) / 2, py0 + 40), "Plaque signalétique", 30, bold=True)
    _centered(d, ((px0 + x1 - 60) / 2, py0 + 95), "Modèle - N° de série - Repère", 26)

    for i, line in enumerate((legend[:3], legend[3:])):
        _centered(d, (width / 2, 950 + i * 60), "     ".join(line), 30)
    return img


def pump_curve(model: ModelDef) -> Image.Image:
    """Flow / head curve through the nominal point (matplotlib)."""
    q_nominal = float(model.specs["debit_nominal"].split()[0].replace(",", "."))
    h_nominal = float(model.specs["hauteur_manometrique"].split()[0].replace(",", "."))
    h_zero = 1.25 * h_nominal
    k = (h_zero - h_nominal) / q_nominal**2
    qs = [q_nominal * 1.4 * i / 60 for i in range(61)]
    hs = [h_zero - k * q * q for q in qs]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(qs, hs, color="#1f4e79", linewidth=2.5)
    ax.plot([q_nominal], [h_nominal], "o", color="#c00000", markersize=9)
    ax.annotate(
        "Point nominal",
        (q_nominal, h_nominal),
        xytext=(12, 12),
        textcoords="offset points",
        fontsize=12,
    )
    ax.set_xlabel("Débit (m³/h)", fontsize=12)
    ax.set_ylabel("Hauteur manométrique (m)", fontsize=12)
    ax.set_title(f"Courbe débit-hauteur - {model.model}", fontsize=14)
    ax.grid(True, alpha=0.4)
    ax.set_xlim(0, q_nominal * 1.4)
    ax.set_ylim(0, h_zero * 1.1)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", metadata={"Software": None}, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def _box(
    d: ImageDraw.ImageDraw, x: float, y: float, w: float, h: float, lines: list[str], size: int = 30
) -> None:
    d.rectangle((x, y, x + w, y + h), fill=WHITE, outline=INK, width=4)
    for i, line in enumerate(lines):
        offset = (i - (len(lines) - 1) / 2) * (size + 8)
        _centered(d, (x + w / 2, y + h / 2 + offset), line, size, bold=(i == 0))


def _arrow(d: ImageDraw.ImageDraw, start: tuple[float, float], end: tuple[float, float]) -> None:
    d.line((start, end), fill=INK, width=5)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    for side in (-1, 1):
        tip = (
            end[0] - 28 * math.cos(angle + side * 0.45),
            end[1] - 28 * math.sin(angle + side * 0.45),
        )
        d.line((end, tip), fill=INK, width=5)


def compressor_circuit(model: ModelDef) -> Image.Image:
    """Block diagram of the air and oil circuits of a screw compressor."""
    img = Image.new("RGB", (1600, 900), WHITE)
    d = ImageDraw.Draw(img)
    _centered(d, (800, 60), f"Circuit d'air et d'huile - {model.model}", 44, bold=True)
    boxes = {
        "filtre": (60, 220, ["Filtre", "à air"]),
        "vis": (380, 220, ["Élément", "vis"]),
        "reservoir": (700, 220, ["Réservoir", "séparateur"]),
        "refroidisseur": (1020, 220, ["Refroidisseur", "huile/air"]),
        "sortie": (1340, 220, ["Sortie", "air comprimé"]),
        "filtre_huile": (540, 560, ["Filtre", "à huile"]),
    }
    for x, y, lines in boxes.values():
        _box(d, x, y, 230, 160, lines)
    for a, b in (
        ("filtre", "vis"),
        ("vis", "reservoir"),
        ("reservoir", "refroidisseur"),
        ("refroidisseur", "sortie"),
    ):
        _arrow(d, (boxes[a][0] + 230, 300), (boxes[b][0], 300))
    _arrow(d, (815, 380), (770, 560))
    _arrow(d, (540, 640), (495, 380))
    _centered(d, (800, 820), "Trait plein : air  -  boucle inférieure : huile de lubrification", 28)
    return img


def electrical_schematic(model: ModelDef) -> Image.Image:
    """Power circuit drawing: three-phase supply, Q1, contactor(s), F2 and the motor."""
    e = model.electrical
    star_delta = e["demarrage"].lower().startswith("étoile")
    img = Image.new("RGB", (1600, 1100), WHITE)
    d = ImageDraw.Draw(img)
    _centered(d, (800, 50), f"Schéma de puissance - {model.model}", 44, bold=True)
    for i, phase in enumerate(("L1", "L2", "L3")):
        x = 260 + i * 70
        d.line((x, 120, x, 900), fill=INK, width=4)
        _centered(d, (x, 100), phase, 28, bold=True)
    blocks = [("Q1", f"Disjoncteur {e['disjoncteur']}", 170)]
    if star_delta:
        blocks += [("KM1", "Contacteur ligne", 330), ("KM2 / KM3", "Étoile / triangle", 450)]
    else:
        blocks += [("KM1", f"Contacteur {e['contacteur']}", 330)]
    blocks += [("F2", f"Relais thermique réglé à {e['relais_thermique']}", 600)]
    for name, text, y in blocks:
        d.rectangle((220, y, 440, y + 90), fill=WHITE, outline=INK, width=4)
        _centered(d, (330, y + 45), name, 32, bold=True)
        d.text((480, y + 45), text, font=pil_font(32), fill=INK, anchor="lm")
    d.ellipse((240, 760, 420, 940), fill=WHITE, outline=INK, width=5)
    _centered(d, (330, 830), "M1", 36, bold=True)
    _centered(d, (330, 875), "3~", 30)
    d.text(
        (480, 850),
        f"Moteur {model.specs['puissance_moteur']}",
        font=pil_font(32),
        fill=INK,
        anchor="lm",
    )
    d.text(
        (480, 1000),
        f"Alimentation {e['alimentation']} - câbles {e['section_cable']}",
        font=pil_font(30),
        fill=INK,
        anchor="lm",
    )
    # Control circuit
    _box(d, 1150, 200, 330, 120, ["T1", "transformateur 24 V"], 28)
    _box(d, 1150, 400, 330, 120, ["S0", "arrêt d'urgence"], 28)
    _box(d, 1150, 600, 330, 120, ["S1", "bouton marche"], 28)
    for y in (320, 520):
        d.line((1315, y, 1315, y + 80), fill=INK, width=4)
    _centered(d, (1315, 780), "vers bobine KM1", 28)
    _centered(d, (1315, 150), "Circuit de commande", 32, bold=True)
    return img


def png_bytes(img: Image.Image) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()
