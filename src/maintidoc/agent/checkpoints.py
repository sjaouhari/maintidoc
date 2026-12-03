"""LangGraph checkpoints of the ticket workflow: encrypted at rest, purged after the retention.

A checkpoint keeps a pending ticket approval while the technician reads the draft (the graph is
stopped by `interrupt()`). It holds the draft and the user id, so it is encrypted with AES
(EncryptedSerializer, key derived from CHECKPOINT_SECRET) and deleted after
`retention.checkpoint_days` (brief §9).

The Postgres saver stores `str`/`int`/`bool` channel values in clear inside its JSON column;
only the other values go through the serializer. The ticket state is therefore kept in a single
dict channel (see `tickets.TicketState`), so that everything personal is encrypted.
"""

from __future__ import annotations

import datetime as dt
import hashlib

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


def encryption_key(secret: str) -> bytes:
    """A 32-byte AES-256 key derived from the secret (the secret is a long random string)."""
    return hashlib.sha256(secret.encode("utf-8")).digest()


def encrypted_serde(secret: str) -> EncryptedSerializer:
    return EncryptedSerializer.from_pycryptodome_aes(key=encryption_key(secret))


def memory_checkpointer(secret: str) -> InMemorySaver:
    """For the unit tests and a stack without Postgres: same encryption, lost at restart."""
    return InMemorySaver(serde=encrypted_serde(secret))


def postgres_checkpointer(conninfo: str, secret: str) -> PostgresSaver:
    """Postgres saver on a small connection pool (the API serves requests from threads)."""
    pool: ConnectionPool = ConnectionPool(
        conninfo,
        min_size=1,
        max_size=4,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    saver = PostgresSaver(pool, serde=encrypted_serde(secret))  # type: ignore[arg-type]
    saver.setup()
    return saver


def purge_old_threads(
    saver: BaseCheckpointSaver[str], days: int, now: dt.datetime | None = None
) -> list[str]:
    """Delete the threads whose last checkpoint is older than `days`; returns their ids."""
    cutoff = (now or dt.datetime.now(dt.UTC)) - dt.timedelta(days=days)
    latest: dict[str, dt.datetime] = {}
    for item in saver.list(None):
        thread_id = str(item.config["configurable"]["thread_id"])
        written = dt.datetime.fromisoformat(item.checkpoint["ts"])
        if thread_id not in latest or written > latest[thread_id]:
            latest[thread_id] = written
    expired = sorted(t for t, written in latest.items() if written < cutoff)
    for thread_id in expired:
        saver.delete_thread(thread_id)
    return expired
