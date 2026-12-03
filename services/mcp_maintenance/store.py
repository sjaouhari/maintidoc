"""SQLite database of the demo maintenance service (its own database, not the app's).

The idempotency key of a ticket is the nonce of its approval token, stored UNIQUE: a replayed
token cannot create a second ticket (hard rule 4).
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mcp_maintenance.seed import Seed

SCHEMA = """
CREATE TABLE IF NOT EXISTS equipment (
    equipment_id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    family TEXT NOT NULL,
    access_group TEXT NOT NULL,
    site TEXT NOT NULL,
    serial TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS interventions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    equipment_id TEXT NOT NULL REFERENCES equipment (equipment_id),
    date TEXT NOT NULL,
    kind TEXT NOT NULL,
    technician TEXT NOT NULL,
    summary TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    equipment_id TEXT NOT NULL REFERENCES equipment (equipment_id),
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    content_hash TEXT,
    idempotency_key TEXT NOT NULL UNIQUE
);
"""


class DuplicateTicketError(Exception):
    """A ticket with this idempotency key already exists."""

    def __init__(self, ticket_id: str) -> None:
        super().__init__(ticket_id)
        self.ticket_id = ticket_id


class MaintenanceStore:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()

    def is_empty(self) -> bool:
        count: int = self._db.execute("SELECT COUNT(*) FROM equipment").fetchone()[0]
        return count == 0

    def load_seed(self, seed: Seed) -> None:
        with self._lock, self._db:
            self._db.executemany(
                "INSERT INTO equipment VALUES "
                "(:equipment_id, :model, :family, :access_group, :site, :serial)",
                [asdict(row) for row in seed.equipment],
            )
            self._db.executemany(
                "INSERT INTO interventions (equipment_id, date, kind, technician, summary) "
                "VALUES (:equipment_id, :date, :kind, :technician, :summary)",
                [asdict(row) for row in seed.interventions],
            )
            self._db.executemany(
                "INSERT INTO tickets VALUES (:ticket_id, :equipment_id, :title, :description, "
                "'ouvert', :created_by, :created_at, NULL, :ticket_id)",
                [asdict(row) for row in seed.tickets],
            )

    def equipment(self, equipment_id: str) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT * FROM equipment WHERE equipment_id = ?", (equipment_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def interventions(self, equipment_id: str) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT date, kind, technician, summary FROM interventions "
            "WHERE equipment_id = ? ORDER BY date DESC, id DESC",
            (equipment_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def open_tickets(self, equipment_id: str) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT ticket_id, title, status, created_at FROM tickets "
            "WHERE equipment_id = ? AND status = 'ouvert' ORDER BY created_at DESC",
            (equipment_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        created_by: str,
        created_at: str,
        content_hash: str,
        idempotency_key: str,
    ) -> str:
        """The new ticket id; DuplicateTicketError if the idempotency key was already used."""
        with self._lock:
            existing = self._db.execute(
                "SELECT ticket_id FROM tickets WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing is not None:
                raise DuplicateTicketError(existing["ticket_id"])
            count = self._db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
            ticket_id = f"TK-{created_at[:4]}-{count + 1:04d}"
            with self._db:
                self._db.execute(
                    "INSERT INTO tickets VALUES (?, ?, ?, ?, 'ouvert', ?, ?, ?, ?)",
                    (
                        ticket_id,
                        equipment_id,
                        title,
                        description,
                        created_by,
                        created_at,
                        content_hash,
                        idempotency_key,
                    ),
                )
            return ticket_id
