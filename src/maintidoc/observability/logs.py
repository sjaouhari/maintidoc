"""Request logs: metadata only (hard rule 8).

One JSON line per request: request id, hashed user id, route, status, latency, counts. The
question and the answer are added only when LOG_CONTENT=true (off by default).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from typing import Any

logger = logging.getLogger("maintidoc.requests")


def hash_user_id(user_id: str, salt: str) -> str:
    """Keyed hash: the same user always gets the same value, which cannot be reversed."""
    return hmac.new(salt.encode("utf-8"), user_id.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def log_request(
    fields: dict[str, Any], content: dict[str, Any] | None = None, log_content: bool = False
) -> None:
    record = dict(fields)
    if log_content and content:
        record["content"] = content
    logger.info(json.dumps(record, ensure_ascii=False, sort_keys=True))
