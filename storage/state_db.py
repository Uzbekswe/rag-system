"""SQLite state database helpers.

Provides a thin wrapper around sqlite3 with four operations used by the
ingestion pipeline and two context managers for connection lifecycle.

Schema is defined in storage/schema.sql and applied idempotently by init_db().
All public functions accept keyword-only arguments after `conn` to prevent
positional-argument mistakes.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"

# PRAGMAs applied to every connection for safety and performance.
_PRAGMAS = [
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA foreign_keys=ON",
    "PRAGMA busy_timeout=5000",
]


def _apply_pragmas(conn: sqlite3.Connection) -> None:
    for pragma in _PRAGMAS:
        conn.execute(pragma)


# ---------------------------------------------------------------------------
# init_db
# ---------------------------------------------------------------------------

def init_db(path: str) -> None:
    """Create (or migrate) the database at *path*.

    - Creates parent directories.
    - Applies PRAGMAs.
    - Runs schema.sql idempotently (all CREATE TABLE IF NOT EXISTS).
    - Commits.
    """
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    try:
        _apply_pragmas(conn)
        schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
        conn.executescript(schema_sql)
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# get_conn — context manager
# ---------------------------------------------------------------------------

@contextmanager
def get_conn(path: str):
    """Context manager that yields an open sqlite3.Connection.

    PRAGMAs and row_factory are set before yielding.
    The caller is responsible for commits; the connection is always closed.
    """
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        _apply_pragmas(conn)
        yield conn
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# ingested_documents helpers
# ---------------------------------------------------------------------------

def upsert_ingested_document(
    conn: sqlite3.Connection,
    *,
    source_type: str,
    source_key: str,
    content_hash: str,
    chunk_count: int,
) -> None:
    """Insert or update an ingested-document record.

    On PK conflict (same source_type + source_key) the existing row is updated
    in-place with the new content_hash, chunk_count, and ingested_at timestamp.
    """
    conn.execute(
        """
        INSERT INTO ingested_documents
               (source_type, source_key, content_hash, chunk_count, ingested_at)
        VALUES (?, ?, ?, ?, datetime('now'))
        ON CONFLICT (source_type, source_key) DO UPDATE SET
            content_hash = excluded.content_hash,
            chunk_count  = excluded.chunk_count,
            ingested_at  = excluded.ingested_at
        """,
        (source_type, source_key, content_hash, chunk_count),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# chunk_contexts helpers
# ---------------------------------------------------------------------------

def get_chunk_context(
    conn: sqlite3.Connection,
    *,
    content_hash: str,
    llm_model_version: str,
) -> str | None:
    """Return the cached situating context, or None on cache miss."""
    row = conn.execute(
        """
        SELECT situating_context
          FROM chunk_contexts
         WHERE content_hash = ? AND llm_model_version = ?
        """,
        (content_hash, llm_model_version),
    ).fetchone()
    return row["situating_context"] if row else None


def put_chunk_context(
    conn: sqlite3.Connection,
    *,
    content_hash: str,
    llm_model_version: str,
    situating_context: str,
) -> None:
    """Insert or replace a chunk context cache entry."""
    conn.execute(
        """
        INSERT OR REPLACE INTO chunk_contexts
               (content_hash, llm_model_version, situating_context, generated_at)
        VALUES (?, ?, ?, datetime('now'))
        """,
        (content_hash, llm_model_version, situating_context),
    )
    conn.commit()
