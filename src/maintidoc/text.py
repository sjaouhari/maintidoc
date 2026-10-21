"""Text helpers shared by the corpus generator, ingestion and evaluation."""

from __future__ import annotations

import re
import unicodedata

_SPACES_RE = re.compile(r"\s+")


def normalize_for_match(text: str) -> str:
    """Comparable form of a text: NFKC, single spaces, case-folded.

    NFKC turns non-breaking spaces into plain spaces and "m³" into "m3", so the same quantity
    written with different spaces or characters compares equal.
    """
    return _SPACES_RE.sub(" ", unicodedata.normalize("NFKC", text)).strip().casefold()


def contains_value(text: str, value: str) -> bool:
    """True if `value` appears in `text` as a whole quantity.

    "500 h" is not found in "1 500 h", "2 bar" is not found in "12 bar" and "5 bar" is not
    found in "0,5 bar": the match may not touch another word character, nor follow a digit
    plus a thousands space or a decimal comma.
    """
    needle = re.escape(normalize_for_match(value))
    pattern = rf"(?<!\w)(?<!\d )(?<!\d,){needle}(?!\w)"
    return re.search(pattern, normalize_for_match(text)) is not None
