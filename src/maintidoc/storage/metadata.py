"""Element metadata: PostgreSQL in the stack, memory in unit tests.

The API reads these rows to re-check access before showing a page or a figure (P9), so every
element keeps its document, version, page, access groups and status.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from maintidoc.config import Settings, get_secret
from maintidoc.schemas import Chunk, ElementRef

SCHEMA_RE = re.compile(r"^[a-z_][a-z0-9_]*$")


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    version: str
    title: str
    doc_type: str
    status: str
    family: str
    models: list[str]
    access_groups: list[str]
    object_key: str
    sha256: str
    pages: int


class MetadataStore(Protocol):
    def ensure_schema(self) -> None: ...

    def get_state(self, key: str) -> str | None: ...

    def set_state(self, key: str, value: str) -> None: ...

    def document_sha(self, document_id: str, version: str) -> str | None: ...

    def documents(self) -> list[tuple[str, str]]: ...

    def replace_document(self, doc: DocumentRecord, chunks: list[Chunk]) -> None: ...

    def delete_document(self, document_id: str, version: str) -> None: ...

    def get_element(self, document_id: str, version: str, element_id: str) -> Chunk | None: ...

    def clear(self) -> None: ...


class MemoryMetadataStore:
    def __init__(self) -> None:
        self.state: dict[str, str] = {}
        self.docs: dict[tuple[str, str], DocumentRecord] = {}
        self.elements: dict[tuple[str, str, str], Chunk] = {}

    def ensure_schema(self) -> None:
        pass

    def get_state(self, key: str) -> str | None:
        return self.state.get(key)

    def set_state(self, key: str, value: str) -> None:
        self.state[key] = value

    def document_sha(self, document_id: str, version: str) -> str | None:
        doc = self.docs.get((document_id, version))
        return doc.sha256 if doc else None

    def documents(self) -> list[tuple[str, str]]:
        return sorted(self.docs)

    def replace_document(self, doc: DocumentRecord, chunks: list[Chunk]) -> None:
        self.delete_document(doc.document_id, doc.version)
        self.docs[(doc.document_id, doc.version)] = doc
        for chunk in chunks:
            self.elements[(doc.document_id, doc.version, chunk.ref.element_id)] = chunk

    def delete_document(self, document_id: str, version: str) -> None:
        self.docs.pop((document_id, version), None)
        for key in [k for k in self.elements if k[:2] == (document_id, version)]:
            del self.elements[key]

    def get_element(self, document_id: str, version: str, element_id: str) -> Chunk | None:
        return self.elements.get((document_id, version, element_id))

    def clear(self) -> None:
        self.docs.clear()
        self.elements.clear()


_TABLES = """
CREATE TABLE IF NOT EXISTS index_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT NOT NULL, version TEXT NOT NULL, title TEXT NOT NULL,
    doc_type TEXT NOT NULL, status TEXT NOT NULL, family TEXT NOT NULL, models TEXT[] NOT NULL,
    access_groups TEXT[] NOT NULL, object_key TEXT NOT NULL, sha256 TEXT NOT NULL,
    pages INTEGER NOT NULL,
    PRIMARY KEY (document_id, version)
);
CREATE TABLE IF NOT EXISTS elements (
    chunk_id TEXT PRIMARY KEY, document_id TEXT NOT NULL, version TEXT NOT NULL,
    page INTEGER NOT NULL, element_id TEXT NOT NULL, element_type TEXT NOT NULL,
    title TEXT NOT NULL, text TEXT NOT NULL, source TEXT NOT NULL, image_key TEXT,
    equipment_family TEXT NOT NULL, equipment_models TEXT[] NOT NULL,
    access_groups TEXT[] NOT NULL, doc_status TEXT NOT NULL,
    FOREIGN KEY (document_id, version) REFERENCES documents ON DELETE CASCADE
);
"""
_ELEMENT_COLUMNS = (
    "chunk_id, document_id, version, page, element_id, element_type, title, text, source, "
    "image_key, equipment_family, equipment_models, access_groups, doc_status"
)


class PostgresMetadataStore:
    def __init__(self, conninfo: str, schema: str = "public") -> None:
        if not SCHEMA_RE.match(schema):
            raise ValueError(f"invalid schema name: {schema!r}")
        self.conninfo, self.schema = conninfo, schema

    def _connect(self) -> psycopg.Connection[Any]:
        conn = psycopg.connect(self.conninfo)
        conn.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(self.schema)))
        return conn

    def ensure_schema(self) -> None:
        with psycopg.connect(self.conninfo) as conn:
            conn.execute(
                sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(self.schema))
            )
        with self._connect() as conn:
            conn.execute(_TABLES)

    def get_state(self, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM index_state WHERE key = %s", (key,)).fetchone()
        return None if row is None else str(row[0])

    def set_state(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO index_state (key, value) VALUES (%s, %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                (key, value),
            )

    def document_sha(self, document_id: str, version: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT sha256 FROM documents WHERE document_id = %s AND version = %s",
                (document_id, version),
            ).fetchone()
        return None if row is None else str(row[0])

    def documents(self) -> list[tuple[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT document_id, version FROM documents ORDER BY 1, 2"
            ).fetchall()
        return [(str(r[0]), str(r[1])) for r in rows]

    def replace_document(self, doc: DocumentRecord, chunks: list[Chunk]) -> None:
        """Delete then insert, in one transaction: re-ingesting a document is idempotent."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM documents WHERE document_id = %s AND version = %s",
                (doc.document_id, doc.version),
            )
            cur.execute(
                "INSERT INTO documents (document_id, version, title, doc_type, status, family, "
                "models, access_groups, object_key, sha256, pages) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    doc.document_id,
                    doc.version,
                    doc.title,
                    doc.doc_type,
                    doc.status,
                    doc.family,
                    doc.models,
                    doc.access_groups,
                    doc.object_key,
                    doc.sha256,
                    doc.pages,
                ),
            )
            cur.executemany(
                f"INSERT INTO elements ({_ELEMENT_COLUMNS}) VALUES ({', '.join(['%s'] * 14)})",  # noqa: S608
                [
                    (
                        c.chunk_id,
                        c.ref.document_id,
                        c.ref.document_version,
                        c.ref.page,
                        c.ref.element_id,
                        c.element_type,
                        c.title,
                        c.text,
                        c.source,
                        c.image_key,
                        c.equipment_family,
                        c.equipment_models,
                        c.access_groups,
                        c.doc_status,
                    )
                    for c in chunks
                ],
            )

    def delete_document(self, document_id: str, version: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM documents WHERE document_id = %s AND version = %s",
                (document_id, version),
            )

    def get_element(self, document_id: str, version: str, element_id: str) -> Chunk | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_ELEMENT_COLUMNS} FROM elements "  # noqa: S608 (fixed column list)
                "WHERE document_id = %s AND version = %s AND element_id = %s",
                (document_id, version, element_id),
            ).fetchone()
        if row is None:
            return None
        ref = ElementRef(
            document_id=row[1], document_version=row[2], page=row[3], element_id=row[4]
        )
        return Chunk(
            chunk_id=row[0],
            ref=ref,
            element_type=row[5],
            title=row[6],
            text=row[7],
            source=row[8],
            image_key=row[9],
            equipment_family=row[10],
            equipment_models=list(row[11]),
            access_groups=list(row[12]),
            doc_status=row[13],
        )

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM documents")


def postgres_params(settings: Settings) -> dict[str, Any]:
    """Connection parameters (the password is read from the environment at call time)."""
    s = settings.services
    return {
        "host": s.postgres_host,
        "port": s.postgres_port,
        "dbname": s.postgres_db,
        "user": s.postgres_user,
        "password": get_secret("POSTGRES_PASSWORD").get_secret_value(),
    }


def postgres_conninfo(settings: Settings) -> str:
    return make_conninfo(**postgres_params(settings))
