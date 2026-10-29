"""Access tokens (JWT, HS256) and the demo password check.

The token only carries the user id: groups and role are read from the user table at every
request, so a changed group takes effect at once and a token can never grant a group.
"""

from __future__ import annotations

import hmac
import time

import jwt

ALGORITHM = "HS256"


class InvalidTokenError(Exception):
    """Missing, malformed, expired or forged token."""


def create_access_token(user_id: str, secret: str, ttl_s: int, now: float | None = None) -> str:
    issued = int(time.time() if now is None else now)
    payload = {"sub": user_id, "iat": issued, "exp": issued + ttl_s}
    return jwt.encode(payload, secret, algorithm=ALGORITHM)


def read_access_token(token: str, secret: str) -> str:
    """The user id of a valid token. Only HS256 is accepted (no "none", no algorithm switch)."""
    try:
        payload = jwt.decode(
            token, secret, algorithms=[ALGORITHM], options={"require": ["sub", "exp", "iat"]}
        )
    except jwt.PyJWTError as error:
        raise InvalidTokenError(type(error).__name__) from error
    return str(payload["sub"])


def password_matches(given: str, expected: str) -> bool:
    """Constant-time comparison, so the response time does not reveal the password."""
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))
