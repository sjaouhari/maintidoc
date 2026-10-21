"""`make corpus`: generate the synthetic corpus from the catalog, deterministically.

Outputs (in `data/generated/`): 38 PDFs, ~120 panel photos with label JSONs, the ground-truth
`manifest.json`, `docs_index.yaml`, `photos_index.json` and `checksums.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from maintidoc.config import REPO_ROOT, get_settings
from maintidoc.corpus.catalog import (
    Catalog,
    catalog_checksum,
    load_catalog,
    model_from_equipment_id,
)
from maintidoc.corpus.documents import all_text_documents
from maintidoc.corpus.manifest import BuiltDocument, build_docs_index, build_manifest, sha256_file
from maintidoc.corpus.pdf import DocumentSpec, build_pdf
from maintidoc.corpus.photos import generate_photos
from maintidoc.corpus.scan import build_scan_pdf


@dataclass(frozen=True)
class CorpusSummary:
    corpus_version: str
    documents: int
    pages: int
    photos: int
    facts: int


def generator_checksum() -> str:
    """SHA-256 of the generator source files: any code change gives a new corpus version."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def corpus_version(catalog_dir: Path, seed: int) -> str:
    """Version of the corpus = hash(catalog files + seed + generator code)."""
    material = f"{catalog_checksum(catalog_dir)}:{seed}:{generator_checksum()}"
    return hashlib.sha256(material.encode()).hexdigest()[:16]


def scan_spec(catalog: Catalog) -> DocumentSpec:
    """Index metadata of the scanned sheet (its pages are images, see scan.py)."""
    scan = catalog.transverse.scan
    model = model_from_equipment_id(scan.equipment_id)
    family, _ = catalog.find_model(model)
    return DocumentSpec(
        document_id=scan.document_id,
        version=scan.version,
        title=f"Fiche d'intervention numérisée – {scan.equipment_id} (fictif)",
        doc_type="fiche_intervention",
        status="current",
        family=family.id,
        models=[model],
        access_groups=[family.access_group],
        header_lines=[],
        blocks=[],
    )


def _write_json(path: Path, data: object) -> None:
    # newline="\n": same bytes on Windows and Linux, so checksums match across machines.
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def generate_corpus(catalog_dir: Path, output_dir: Path, seed: int) -> CorpusSummary:
    catalog = load_catalog(catalog_dir)
    version = corpus_version(catalog_dir, seed)
    pdf_dir, photo_dir = output_dir / "pdfs", output_dir / "photos"
    for directory in (pdf_dir, photo_dir):  # stale files from an older run would break checksums
        if directory.exists():
            shutil.rmtree(directory)
    pdf_dir.mkdir(parents=True)

    built: list[BuiltDocument] = []
    for spec in all_text_documents(catalog):
        placed, pages = build_pdf(spec, pdf_dir / spec.filename)
        built.append((spec, placed, pages))
    sheet = scan_spec(catalog)
    placed, pages = build_scan_pdf(catalog, pdf_dir / sheet.filename, seed)
    built.append((sheet, placed, pages))

    labels = generate_photos(catalog, photo_dir, seed)
    manifest = build_manifest(catalog, built, version, seed)
    _write_json(output_dir / "manifest.json", manifest)
    (output_dir / "docs_index.yaml").write_text(
        yaml.safe_dump(
            build_docs_index(built, pdf_dir, version), allow_unicode=True, sort_keys=False
        ),
        encoding="utf-8",
        newline="\n",
    )
    _write_json(
        output_dir / "photos_index.json",
        {"corpus_version": version, "photos": [label.to_json() for label in labels]},
    )

    files = sorted(p for p in output_dir.rglob("*") if p.is_file() and p.name != "checksums.json")
    checksums = {p.relative_to(output_dir).as_posix(): sha256_file(p) for p in files}
    _write_json(output_dir / "checksums.json", {"corpus_version": version, "files": checksums})
    return CorpusSummary(
        version, len(built), sum(p for _, _, p in built), len(labels), len(manifest["facts"])
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Génère le corpus synthétique de MaintiDoc.")
    parser.add_argument(
        "--output", type=Path, help="dossier de sortie (défaut : corpus.output_dir)"
    )
    parser.add_argument("--seed", type=int, help="graine (défaut : corpus.seed)")
    args = parser.parse_args(argv)
    settings = get_settings()
    output = args.output or REPO_ROOT / settings.corpus.output_dir
    seed = settings.corpus.seed if args.seed is None else args.seed
    summary = generate_corpus(REPO_ROOT / settings.corpus.catalog_dir, output, seed)
    print(
        f"Corpus {summary.corpus_version} : {summary.documents} PDF ({summary.pages} pages), "
        f"{summary.photos} photos, {summary.facts} faits -> {output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
