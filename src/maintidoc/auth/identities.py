"""Messaging accounts linked to application users (V4, L4.2).

A user logged in on the web interface asks for a one-time code. Sent to the bot (`/start CODE`),
the code links the Telegram account to that user. For each message, the bot then obtains a short
access token of the linked user: every permission is still checked by the API with that token.

- Codes: 8 characters, valid 10 minutes, single use (deleted when redeemed), stored hashed.
- Links: the Telegram account id is stored as an HMAC with `USER_HASH_SALT` (minimization):
  the database never holds the raw id.
PostgreSQL in the stack, memory in unit tests.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import psycopg

Channel = Literal["telegram"]
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I/L: easy to type on a phone
CODE_LENGTH = 8
CODE_TTL_S = 600


def new_code() -> str:
    return "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))


def normalize_code(code: str) -> str:
    return "".join(code.split()).upper()


def code_hash(code: str) -> str:
    return hashlib.sha256(normalize_code(code).encode("utf-8")).hexdigest()


def account_hash(channel: Channel, external_id: str, salt: str) -> str:
    message = f"{channel}:{external_id}".encode()
    return hmac.new(salt.encode("utf-8"), message, hashlib.sha256).hexdigest()


class IdentityStore(Protocol):
    def ensure_schema(self) -> None: ...

    def save_code(self, code_digest: str, user_id: str, expires_at: float) -> None:
        """Store a new code; the user's previous codes are deleted."""
        ...

    def take_code(self, code_digest: str) -> tuple[str, float] | None:
        """Delete the code and return (user_id, expires_at): a code works once."""
        ...

    def link(self, channel: Channel, account: str, user_id: str, now: float) -> None: ...

    def linked_user(self, channel: Channel, account: str) -> str | None: ...

    def unlink_user(self, channel: Channel, user_id: str) -> int: ...


class MemoryIdentityStore:
    def __init__(self) -> None:
        self.codes: dict[str, tuple[str, float]] = {}
        self.links: dict[tuple[str, str], str] = {}
        self._lock = threading.Lock()

    def ensure_schema(self) -> None:
        pass

    def save_code(self, code_digest: str, user_id: str, expires_at: float) -> None:
        with self._lock:
            for digest in [d for d, (u, _) in self.codes.items() if u == user_id]:
                del self.codes[digest]
            self.codes[code_digest] = (user_id, expires_at)

    def take_code(self, code_digest: str) -> tuple[str, float] | None:
        with self._lock:
            return self.codes.pop(code_digest, None)

    def link(self, channel: Channel, account: str, user_id: str, now: float) -> None:
        with self._lock:
            self.links[(channel, account)] = user_id

    def linked_user(self, channel: Channel, account: str) -> str | None:
        return self.links.get((channel, account))

    def unlink_user(self, channel: Channel, user_id: str) -> int:
        with self._lock:
            keys = [k for k, u in self.links.items() if k[0] == channel and u == user_id]
            for key in keys:
                del self.links[key]
            return len(keys)


_TABLES = """
CREATE TABLE IF NOT EXISTS link_codes (
    code_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires_at DOUBLE PRECISION NOT NULL
);
CREATE TABLE IF NOT EXISTS account_links (
    channel TEXT NOT NULL, account_hash TEXT NOT NULL, user_id TEXT NOT NULL,
    linked_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (channel, account_hash)
);
"""


class PostgresIdentityStore:
    def __init__(self, conninfo: str) -> None:
        self.conninfo = conninfo

    def _connect(self) -> psycopg.Connection[Any]:
        return psycopg.connect(self.conninfo)

    def ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(_TABLES)

    def save_code(self, code_digest: str, user_id: str, expires_at: float) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM link_codes WHERE user_id = %s", (user_id,))
            conn.execute(
                "INSERT INTO link_codes (code_hash, user_id, expires_at) VALUES (%s, %s, %s)",
                (code_digest, user_id, expires_at),
            )

    def take_code(self, code_digest: str) -> tuple[str, float] | None:
        with self._connect() as conn:
            row = conn.execute(
                "DELETE FROM link_codes WHERE code_hash = %s RETURNING user_id, expires_at",
                (code_digest,),
            ).fetchone()
        return None if row is None else (str(row[0]), float(row[1]))

    def link(self, channel: Channel, account: str, user_id: str, now: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO account_links (channel, account_hash, user_id, linked_at) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (channel, account_hash) "
                "DO UPDATE SET user_id = EXCLUDED.user_id, linked_at = EXCLUDED.linked_at",
                (channel, account, user_id, now),
            )

    def linked_user(self, channel: Channel, account: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id FROM account_links WHERE channel = %s AND account_hash = %s",
                (channel, account),
            ).fetchone()
        return None if row is None else str(row[0])

    def unlink_user(self, channel: Channel, user_id: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM account_links WHERE channel = %s AND user_id = %s", (channel, user_id)
            )
            return cursor.rowcount


@dataclass
class Identities:
    """Linking rules over a store; `salt` is USER_HASH_SALT."""

    store: IdentityStore
    salt: str
    clock: Callable[[], float] = time.time

    def create_code(self, user_id: str) -> str:
        code = new_code()
        self.store.save_code(code_hash(code), user_id, self.clock() + CODE_TTL_S)
        return code

    def redeem(self, channel: Channel, external_id: str, code: str) -> str | None:
        """The linked user id, or None for an unknown, used or expired code."""
        taken = self.store.take_code(code_hash(code))
        if taken is None or taken[1] < self.clock():
            return None
        user_id = taken[0]
        self.store.link(
            channel, account_hash(channel, external_id, self.salt), user_id, self.clock()
        )
        return user_id

    def user_of(self, channel: Channel, external_id: str) -> str | None:
        return self.store.linked_user(channel, account_hash(channel, external_id, self.salt))

    def unlink(self, channel: Channel, user_id: str) -> int:
        return self.store.unlink_user(channel, user_id)
