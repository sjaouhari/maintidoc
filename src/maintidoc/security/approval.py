"""Approval tokens (hard rule 4): a ticket is created only with a token bound to the user and to
the exact content they approved.

    token   = base64url(payload) + "." + base64url(HMAC_SHA256(APPROVAL_SECRET, payload))
    payload = {"user_id", "content_hash", "request_id", "nonce", "exp"} (canonical JSON)

The API mints the token when the technician approves a draft; the MCP server checks it again
before creating the ticket. The nonce is the idempotency key: the server stores it with a UNIQUE
constraint, so replaying a token returns the same ticket (`duplicate=true`) instead of a new one.
A changed title or description changes `content_hash`: the old token no longer matches.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass

NONCE_BYTES = 16


class InvalidApprovalError(Exception):
    """Malformed, forged, expired token, or bound to another user or another content."""


@dataclass(frozen=True)
class ApprovalPayload:
    user_id: str
    content_hash: str
    request_id: str
    nonce: str
    exp: int


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def _signature(payload: bytes, secret: str) -> bytes:
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).digest()


def create_approval_token(
    user_id: str,
    content_hash: str,
    request_id: str,
    secret: str,
    ttl_s: int,
    now: float | None = None,
) -> str:
    """A fresh single-use token: a new random nonce at each approval."""
    payload = {
        "user_id": user_id,
        "content_hash": content_hash,
        "request_id": request_id,
        "nonce": secrets.token_hex(NONCE_BYTES),
        "exp": int(time.time() if now is None else now) + ttl_s,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"{_b64encode(raw)}.{_b64encode(_signature(raw, secret))}"


def verify_approval_token(
    token: str,
    secret: str,
    user_id: str,
    content_hash: str,
    now: float | None = None,
) -> ApprovalPayload:
    """The payload of a valid token for this user and this exact content, else an error."""
    try:
        encoded_payload, encoded_signature = token.split(".")
        raw = _b64decode(encoded_payload)
        signature = _b64decode(encoded_signature)
    except (ValueError, binascii.Error) as error:
        raise InvalidApprovalError("jeton d'approbation mal formé") from error
    if not hmac.compare_digest(signature, _signature(raw, secret)):
        raise InvalidApprovalError("signature du jeton d'approbation invalide")
    try:
        data = json.loads(raw)
        payload = ApprovalPayload(
            user_id=str(data["user_id"]),
            content_hash=str(data["content_hash"]),
            request_id=str(data["request_id"]),
            nonce=str(data["nonce"]),
            exp=int(data["exp"]),
        )
    except (ValueError, KeyError, TypeError) as error:
        raise InvalidApprovalError("contenu du jeton d'approbation invalide") from error
    if payload.exp < int(time.time() if now is None else now):
        raise InvalidApprovalError("jeton d'approbation expiré")
    if not hmac.compare_digest(payload.user_id, user_id):
        raise InvalidApprovalError("jeton d'approbation émis pour un autre utilisateur")
    if not hmac.compare_digest(payload.content_hash, content_hash):
        raise InvalidApprovalError("le contenu du ticket diffère du contenu approuvé")
    return payload
