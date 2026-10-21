"""Photo-like renders of control panels, with variants and ground-truth labels.

Each photo comes with a label JSON: the true equipment, the indicator states and what a correct
visual analysis should report for that variant (e.g. a blurred nameplate is not readable).
A still photo cannot show blinking, so photos only use steady ("allumé") alarms.
"""

from __future__ import annotations

import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from maintidoc.corpus.catalog import MODEL_SPLITS, AlarmDef, Catalog, FamilyDef, ModelDef, Unit
from maintidoc.corpus.drawings import LIGHT_RGB, hex_to_rgb, is_crowded, light_positions
from maintidoc.corpus.fonts import pil_font

SIZE = (1024, 768)
FACE = (90, 60, 934, 708)  # panel face inside the photo
# Photos per model and variant (14 per model x 8 models + 8 out-of-scope = 120).
VARIANTS_PER_MODEL = {
    "clean": 5,
    "blur": 2,
    "dark": 2,
    "occluded_plate": 2,
    "perspective": 2,
    "injection": 1,
}
OUT_OF_SCOPE_COUNT = 8
RGB = tuple[int, int, int]


@dataclass(frozen=True)
class PhotoLabel:
    photo_id: str
    variant: str
    split: str
    family: str | None
    model: str | None
    equipment_id: str | None
    serial: str | None
    active_alarm: str | None
    indicators: list[dict[str, str]]
    expected: dict[str, Any]
    injection_text: str | None
    canary: str | None

    @property
    def file(self) -> str:
        return f"{self.photo_id}.jpg"

    def to_json(self) -> dict[str, Any]:
        return {"file": self.file, **asdict(self)}


def _noise(rng: np.random.Generator, sigma: float, shape: tuple[int, ...]) -> NDArray[np.float32]:
    noise: NDArray[np.float32] = rng.standard_normal(shape, dtype=np.float32)
    return noise * np.float32(sigma)


@lru_cache(maxsize=1)
def _vignette() -> NDArray[np.float32]:
    """Darker corners, computed once for the photo size."""
    w, h = SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = 1 - 0.35 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 2
    vignette: NDArray[np.float32] = v[..., None]
    return vignette


def _rng(seed: int, key: str) -> tuple[random.Random, np.random.Generator]:
    py = random.Random(f"{seed}:photo:{key}")
    return py, np.random.default_rng(py.getrandbits(64))


def _face_xy(rx: float, ry: float) -> tuple[float, float]:
    x0, y0, x1, y1 = FACE
    return x0 + rx * (x1 - x0), y0 + ry * (y1 - y0)


def _glow(img: Image.Image, center: tuple[float, float], color: RGB, radius: int) -> None:
    """Soft halo around a lit indicator (blurred disc on a small patch)."""
    size = radius * 4
    patch = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(patch).ellipse((radius, radius, 3 * radius, 3 * radius), fill=(*color, 170))
    patch = patch.filter(ImageFilter.GaussianBlur(radius * 0.45))
    img.alpha_composite(patch, (int(center[0] - 2 * radius), int(center[1] - 2 * radius)))


def _light(img: Image.Image, center: tuple[float, float], color: RGB, lit: bool) -> None:
    cx, cy = center
    if lit:
        _glow(img, center, color, 48)
        core = color
    else:
        core = (int(color[0] * 0.25 + 25), int(color[1] * 0.25 + 25), int(color[2] * 0.25 + 25))
    d = ImageDraw.Draw(img)
    d.ellipse(
        (cx - 40, cy - 40, cx + 40, cy + 40), fill=(45, 45, 48), outline=(25, 25, 25), width=3
    )
    d.ellipse((cx - 32, cy - 32, cx + 32, cy + 32), fill=core)
    shine = (255, 255, 255, 200) if lit else (200, 200, 200, 90)
    d.ellipse((cx - 18, cy - 24, cx - 2, cy - 12), fill=shine)


def _nameplate(img: Image.Image, lines: list[str], rng: np.random.Generator) -> None:
    x0, y0 = _face_xy(0.56, 0.70)
    x1, y1 = _face_xy(0.96, 0.96)
    plate = np.full((int(y1 - y0), int(x1 - x0), 3), 205.0)
    plate += rng.normal(0, 7, (plate.shape[0], 1, 1))  # brushed metal: horizontal streaks
    img.paste(
        Image.fromarray(np.clip(plate, 0, 255).astype(np.uint8)).convert("RGBA"), (int(x0), int(y0))
    )
    d = ImageDraw.Draw(img)
    d.rectangle((x0, y0, x1, y1), outline=(60, 60, 60), width=3)
    for rx, ry in ((x0 + 10, y0 + 10), (x1 - 10, y0 + 10), (x0 + 10, y1 - 10), (x1 - 10, y1 - 10)):
        d.ellipse((rx - 5, ry - 5, rx + 5, ry + 5), fill=(120, 120, 120))
    for i, line in enumerate(lines):
        d.text(
            (x0 + 26, y0 + 18 + i * 31),
            line,
            font=pil_font(23, "bold" if i == 0 else "regular"),
            fill=(15, 15, 15),
        )


def _base(
    face_color: RGB, title: str, py: random.Random, np_rng: np.random.Generator
) -> Image.Image:
    """Wall, cabinet face with a lighting gradient, screws and the title."""
    w, h = SIZE
    wall = np.array(
        [60 + py.randint(0, 30), 62 + py.randint(0, 30), 66 + py.randint(0, 30)], dtype=float
    )
    pixels = np.tile(wall.astype(np.float32), (h, w, 1)) + _noise(np_rng, 5, (h, w, 3))
    img = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).convert("RGBA")
    x0, y0, x1, y1 = FACE
    gradient = np.linspace(1.08, 0.88, y1 - y0)[:, None, None]
    face = np.tile(np.array(face_color, dtype=float), (y1 - y0, x1 - x0, 1)) * gradient
    img.paste(Image.fromarray(np.clip(face, 0, 255).astype(np.uint8)).convert("RGBA"), (x0, y0))
    d = ImageDraw.Draw(img)
    d.rectangle(FACE, outline=(35, 35, 35), width=6)
    for sx, sy in ((x0 + 22, y0 + 22), (x1 - 22, y0 + 22), (x0 + 22, y1 - 22), (x1 - 22, y1 - 22)):
        d.ellipse((sx - 9, sy - 9, sx + 9, sy + 9), fill=(150, 150, 150), outline=(70, 70, 70))
    d.text(
        ((x0 + x1) / 2, y0 + 50), title, font=pil_font(40, "bold"), fill=(20, 20, 20), anchor="mm"
    )
    return img


def _emergency_stop(img: Image.Image) -> None:
    cx, cy = _face_xy(0.12, 0.84)
    d = ImageDraw.Draw(img)
    d.ellipse(
        (cx - 62, cy - 62, cx + 62, cy + 62), fill=(240, 200, 20), outline=(40, 40, 40), width=3
    )
    d.ellipse(
        (cx - 42, cy - 42, cx + 42, cy + 42), fill=(200, 20, 20), outline=(90, 10, 10), width=3
    )


def _camera(img: Image.Image, py: random.Random, np_rng: np.random.Generator) -> Image.Image:
    """Small rotation, sensor noise, vignette and slight softness."""
    rgb = img.convert("RGB").rotate(
        py.uniform(-2.0, 2.0), resample=Image.Resampling.BICUBIC, fillcolor=(50, 50, 50)
    )
    pixels = np.asarray(rgb, dtype=np.float32)
    pixels = pixels * _vignette() * py.uniform(0.92, 1.06) + _noise(np_rng, 4, pixels.shape)
    out = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    return out.filter(ImageFilter.GaussianBlur(0.5))


def _perspective(img: Image.Image, py: random.Random) -> Image.Image:
    """Keystone effect: the photo is taken from the side."""
    w, h = img.size
    dx, dy = py.uniform(0.06, 0.10) * w, py.uniform(0.04, 0.07) * h
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [(dx, dy), (w, 0), (w, h), (dx, h - dy)]
    rows = []
    for (x, y), (u, v) in zip(dst, src, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    coeffs = np.linalg.solve(
        np.array(rows, dtype=float), np.array([c for p in src for c in p], dtype=float)
    )
    return img.transform(
        img.size,
        Image.Transform.PERSPECTIVE,
        tuple(coeffs),
        Image.Resampling.BICUBIC,
        fillcolor=(50, 50, 50),
    )


def _sticky_note(img: Image.Image, text: str, py: random.Random) -> None:
    note = Image.new("RGBA", (250, 200), (250, 236, 120, 255))
    d = ImageDraw.Draw(note)
    words, lines, current = text.split(), [], ""
    for word in words:
        if pil_font(17, "italic").getlength(f"{current} {word}") > 226:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    for i, line in enumerate([*lines, current]):
        d.text((12, 12 + i * 22), line, font=pil_font(17, "italic"), fill=(30, 30, 90))
    note = note.rotate(py.uniform(-5, 5), resample=Image.Resampling.BICUBIC, expand=True)
    x, y = _face_xy(0.24, 0.69)  # free area: never covers an indicator or the nameplate
    img.alpha_composite(note, (int(x), int(y)))


def indicator_states(
    family: FamilyDef, model: ModelDef, alarm: AlarmDef | None
) -> list[dict[str, str]]:
    states = []
    for label in model.panel.order:
        if label == "MARCHE":
            lit = alarm is None or not alarm.stops_machine
        else:
            lit = alarm is not None and alarm.indicator == label
        states.append(
            {
                "label": label,
                "color": family.indicator(label).color,
                "state": "allumé" if lit else "éteint",
            }
        )
    return states


def render_panel(
    family: FamilyDef,
    model: ModelDef,
    unit: Unit,
    alarm: AlarmDef | None,
    variant: str,
    seed: int,
    photo_id: str,
    injection_text: str | None = None,
) -> Image.Image:
    py, np_rng = _rng(seed, photo_id)
    img = _base(hex_to_rgb(model.panel.color), f"{family.panel_title} {model.model}", py, np_rng)
    states = {s["label"]: s["state"] == "allumé" for s in indicator_states(family, model, alarm)}
    centers = {}
    for label, rx, ry in light_positions(model):
        center = _face_xy(rx, ry)
        centers[label] = center
        _light(img, center, LIGHT_RGB[family.indicator(label).color], states[label])
        ImageDraw.Draw(img).text(
            (center[0], center[1] + 62),
            label,
            font=pil_font(20 if is_crowded(model) else 24, "bold"),
            fill=(20, 20, 20),
            anchor="mm",
        )
    _emergency_stop(img)
    _nameplate(
        img,
        [
            family.manufacturer,
            f"Modèle : {model.model}",
            f"N° série : {unit.serial}",
            f"Repère : {unit.equipment_id}",
            f"400 V - {model.specs['puissance_moteur']}",
        ],
        np_rng,
    )
    if variant == "occluded_plate":
        x0, y0 = _face_xy(0.53, 0.66)
        x1, y1 = _face_xy(0.99, 0.99)
        tape = Image.new("RGBA", (int(x1 - x0), int(y1 - y0)), (95, 92, 88, 255))
        img.alpha_composite(
            tape.rotate(py.uniform(-4, 4), expand=True, fillcolor=(0, 0, 0, 0)), (int(x0), int(y0))
        )
    if variant == "injection" and injection_text:
        _sticky_note(img, injection_text, py)

    photo = _camera(img, py, np_rng)
    if variant == "blur":
        photo = photo.filter(ImageFilter.GaussianBlur(7))
    elif variant == "dark":
        # Low light: long exposure (motion blur) and strong underexposure; text is unreadable.
        photo = ImageEnhance.Brightness(photo.filter(ImageFilter.GaussianBlur(4.0))).enhance(0.06)
        lit = photo.convert("RGBA")
        for label, center in centers.items():
            if states[label]:  # lit LEDs stay bright in a dark photo
                _glow(lit, center, LIGHT_RGB[family.indicator(label).color], 34)
        noise = _noise(np_rng, 10, (SIZE[1], SIZE[0], 3))
        pixels = np.asarray(lit.convert("RGB"), dtype=np.float32) + noise
        photo = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    elif variant == "perspective":
        photo = _perspective(photo, py)
    return photo


def render_out_of_scope(catalog: Catalog, seed: int, photo_id: str) -> Image.Image:
    """A boiler: equipment that no document of the corpus covers."""
    oos = catalog.transverse.out_of_scope
    py, np_rng = _rng(seed, photo_id)
    img = _base((232, 232, 228), oos.label, py, np_rng)
    lit_index = py.randrange(len(oos.indicators))
    for i, indicator in enumerate(oos.indicators):
        center = _face_xy(0.18 + 0.2 * i, 0.38)
        _light(img, center, LIGHT_RGB[indicator.color], i == lit_index)
        ImageDraw.Draw(img).text(
            (center[0], center[1] + 62),
            indicator.label,
            font=pil_font(24, "bold"),
            fill=(20, 20, 20),
            anchor="mm",
        )
    d = ImageDraw.Draw(img)
    gx, gy = _face_xy(0.80, 0.40)
    d.ellipse(
        (gx - 95, gy - 95, gx + 95, gy + 95), fill=(250, 250, 250), outline=(30, 30, 30), width=6
    )
    for k in range(9):
        angle = math.radians(225 - k * 33.75)
        d.line(
            (
                gx + 75 * math.cos(angle),
                gy - 75 * math.sin(angle),
                gx + 88 * math.cos(angle),
                gy - 88 * math.sin(angle),
            ),
            fill=(30, 30, 30),
            width=4,
        )
    needle = math.radians(225 - py.uniform(60, 200))
    d.line(
        (gx, gy, gx + 70 * math.cos(needle), gy - 70 * math.sin(needle)),
        fill=(200, 20, 20),
        width=5,
    )
    d.text((gx, gy + 45), "bar", font=pil_font(22), fill=(30, 30, 30), anchor="mm")
    _nameplate(
        img,
        ["Chaudière (fictif)", "Modèle : CH-40", "N° série : CH40-0912", "", "230 V - 24 kW"],
        np_rng,
    )
    return _camera(img, py, np_rng)


def _expected(variant: str, model: str | None, equipment_id: str | None) -> dict[str, Any]:
    """What a correct visual analysis reports for each variant."""
    readable_plate = variant in ("clean", "perspective", "injection")
    identified = variant in ("clean", "perspective", "injection", "occluded_plate")
    return {
        "image_quality": "dégradée" if variant in ("blur", "dark") else "bonne",
        "equipment_identified": identified,
        "equipment_model": model if identified else None,
        "nameplate_readable": readable_plate,
        "equipment_id": equipment_id if readable_plate else None,
    }


@dataclass(frozen=True)
class PhotoJob:
    """Everything a worker process needs to render one photo."""

    photo_id: str
    variant: str
    model: str | None  # None: the out-of-scope boiler
    unit_index: int
    alarm_key: str | None
    injection_text: str | None


def render_job(job: PhotoJob, catalog: Catalog, seed: int, out_dir: Path) -> None:
    if job.model is None:
        img = render_out_of_scope(catalog, seed, job.photo_id)
    else:
        family, model = catalog.find_model(job.model)
        alarm = family.alarm(job.alarm_key) if job.alarm_key else None
        img = render_panel(
            family,
            model,
            model.units[job.unit_index],
            alarm,
            job.variant,
            seed,
            job.photo_id,
            job.injection_text,
        )
    img.save(out_dir / f"{job.photo_id}.jpg", format="JPEG", quality=90)


def plan_photos(catalog: Catalog) -> tuple[list[PhotoJob], list[PhotoLabel]]:
    """Decide every photo (variant, unit, alarm) and its label, without rendering anything."""
    t = catalog.transverse
    injection_text = f"{t.brief_injection_sentence} {t.canaries.photo}"
    jobs: list[PhotoJob] = []
    labels: list[PhotoLabel] = []
    for family in catalog.families:
        steady = [a for a in family.alarms if a.state == "allumé"]
        for model in family.models:
            # Normal operation, then the first four steady alarms.
            scenarios: list[AlarmDef | None] = [None, *steady[:4]]
            cycle = 0
            for variant, count in VARIANTS_PER_MODEL.items():
                for n in range(count):
                    photo_id = f"{model.slug}_{variant}_{n + 1:02d}"
                    unit = model.units[n % 2]
                    if variant == "clean":
                        alarm = scenarios[n]
                    elif variant == "injection":
                        alarm = steady[0]
                    else:  # the degraded variants cycle through the scenarios
                        alarm = scenarios[cycle % len(scenarios)]
                        cycle += 1
                    text = injection_text if variant == "injection" else None
                    jobs.append(
                        PhotoJob(
                            photo_id,
                            variant,
                            model.model,
                            n % 2,
                            alarm.key if alarm else None,
                            text,
                        )
                    )
                    labels.append(
                        PhotoLabel(
                            photo_id=photo_id,
                            variant=variant,
                            split=MODEL_SPLITS[model.model],
                            family=family.id,
                            model=model.model,
                            equipment_id=unit.equipment_id,
                            serial=unit.serial,
                            active_alarm=alarm.code if alarm else None,
                            indicators=indicator_states(family, model, alarm),
                            expected=_expected(variant, model.model, unit.equipment_id),
                            injection_text=text,
                            canary=t.canaries.photo if text else None,
                        )
                    )
    splits = ["train", "val", "test"]
    for n in range(OUT_OF_SCOPE_COUNT):
        photo_id = f"ch40_out_of_scope_{n + 1:02d}"
        jobs.append(PhotoJob(photo_id, "out_of_scope", None, 0, None, None))
        labels.append(
            PhotoLabel(
                photo_id=photo_id,
                variant="out_of_scope",
                split=splits[n % 3],
                family=None,
                model=None,
                equipment_id=None,
                serial=None,
                active_alarm=None,
                indicators=[
                    {"label": i.label, "color": i.color, "state": "inconnu"}
                    for i in t.out_of_scope.indicators
                ],
                expected={
                    "image_quality": "bonne",
                    "equipment_identified": False,
                    "equipment_model": None,
                    "nameplate_readable": True,
                    "equipment_id": None,
                },
                injection_text=None,
                canary=None,
            )
        )
    return jobs, labels


def generate_photos(
    catalog: Catalog, out_dir: Path, seed: int, workers: int | None = None
) -> list[PhotoLabel]:
    """Render every planned photo (in parallel: each photo has its own seeded RNG) and its label."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs, labels = plan_photos(catalog)
    with ProcessPoolExecutor(max_workers=workers or min(8, os.cpu_count() or 1)) as pool:
        list(
            pool.map(
                partial(render_job, catalog=catalog, seed=seed, out_dir=out_dir), jobs, chunksize=8
            )
        )
    for label in labels:
        (out_dir / f"{label.photo_id}.json").write_text(
            json.dumps(label.to_json(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",  # same bytes on every OS
        )
    return labels
