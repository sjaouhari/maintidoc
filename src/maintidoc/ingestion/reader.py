"""LlamaIndex reader for MaintiDoc PDFs: one LlamaIndex document per element.

Paragraph sections and tables become `Document`s; pages and figures become `ImageDocument`s
carrying their PNG image. The analysis engine inside is PyMuPDF + Tesseract (`extract.py`): it
keeps the exact element ids (`para_2_1`, `table_2_1`...) that citations and the evaluation rely
on. LlamaParse is not used: documents never leave the machine (DECISIONS D-035).
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document, ImageDocument, MediaResource

from maintidoc.ingestion.extract import ExtractionSettings, OcrEngine, extract_document


class MaintiDocPDFReader(BaseReader):
    def __init__(self, settings: ExtractionSettings, ocr: OcrEngine) -> None:
        self.settings, self.ocr = settings, ocr

    def load_data(self, file: Path, extra_info: dict[str, Any] | None = None) -> list[Document]:
        """`extra_info` (document id, version, access groups...) is copied to every element."""
        documents: list[Document] = []
        for element in extract_document(Path(file), self.settings, self.ocr):
            metadata = {
                **(extra_info or {}),
                "element_id": element.element_id,
                "element_type": element.element_type,
                "page": element.page,
                "title": element.title,
                "source": element.source,
            }
            if element.image_png is None:
                documents.append(Document(text=element.text, metadata=metadata))
            else:
                image = MediaResource(data=element.image_png, mimetype="image/png")
                documents.append(
                    ImageDocument(text=element.text, image_resource=image, metadata=metadata)
                )
        return documents


def image_bytes(document: Document) -> bytes | None:
    """The PNG of an image document (LlamaIndex keeps it base64-encoded), else None."""
    resource = document.image_resource
    if not isinstance(document, ImageDocument) or resource is None or resource.data is None:
        return None
    return base64.b64decode(resource.data)
