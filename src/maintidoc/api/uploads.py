"""PDF upload checks (D-040): size, real format from the first bytes, readable, page count.

An uploaded PDF is untrusted data like the corpus: it goes through the same ingestion, its text
is never an instruction, and the canary checks apply to the answers that cite it.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any

import pymupdf

from maintidoc.config import ApiSettings
from maintidoc.ingestion.pipeline import UPLOAD_PREFIX

PDF_MAGIC = b"%PDF-"


class UploadRejectedError(ValueError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def check_pdf(data: bytes, limits: ApiSettings) -> int:
    """The number of pages of an acceptable PDF, else UploadRejectedError (French message)."""
    if len(data) > limits.max_pdf_bytes:
        raise UploadRejectedError(
            413, f"PDF trop volumineux (maximum {limits.max_pdf_bytes // (1024 * 1024)} Mo)."
        )
    if not data.startswith(PDF_MAGIC):
        raise UploadRejectedError(415, "Seuls les fichiers PDF sont acceptés.")
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as error:
        raise UploadRejectedError(400, "PDF illisible ou endommagé.") from error
    with document:
        if document.needs_pass:
            raise UploadRejectedError(400, "PDF protégé par un mot de passe.")
        pages = int(document.page_count)
    if not 1 <= pages <= limits.max_pdf_pages:
        raise UploadRejectedError(413, f"Le PDF doit avoir de 1 à {limits.max_pdf_pages} pages.")
    return pages


def upload_document_id(title: str) -> str:
    """televerse_<title in lowercase ascii>, e.g. "Manuel CV-55" -> televerse_manuel_cv_55."""
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_title.lower()).strip("_")[:40].strip("_")
    return UPLOAD_PREFIX + (slug or "document")


def upload_entry(
    data: bytes,
    pages: int,
    title: str,
    version: str,
    family: str,
    models: list[str],
    access_groups: list[str],
) -> dict[str, Any]:
    """The same fields as a docs_index.yaml entry, so the corpus ingestion code indexes it."""
    document_id = upload_document_id(title)
    return {
        "document_id": document_id,
        "version": version,
        "title": title,
        "doc_type": "televerse",
        "status": "current",
        "family": family,
        "models": models,
        "access_groups": access_groups,
        "file": f"pdfs/{document_id}_v{version}.pdf",
        "pages": pages,
        "sha256": hashlib.sha256(data).hexdigest(),
    }
