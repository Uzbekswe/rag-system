"""SQLite state DB — thin connector + three hot-path helpers.

Design (see CLAUDE.md Rule 2 — simplicity first):

  * `init_db(path)` applies `schema.sql` once at startup. Idempotent.
  * `get_conn(path)` yields a configured `sqlite3.Connection` with the
    project's standard PRAGMAs. Use this in every call site.
  * Three helpers wrap the hot-path operations called from many places:
        - upsert_ingested_document  (called per-document, 5 loaders)
        - get_chunk_context         (called per-chunk, contextual cache)
        - put_chunk_context         (called per-chunk, contextual cache)
    Everything else (traces, query_log) is single-writer and writes
    raw SQL at the call site — no helper layer needed yet.

  * Connections are opened in autocommit mode (`isolation_level=None`)
    to avoid Python sqlite3's implicit-transaction surprise. For batch
    ingestion, the caller wraps the loop in an explicit BEGIN/COMMIT:

        with get_conn() as conn:
            conn.execute("BEGIN")
            try:
                for chunk in chunks:
                    put_chunk_context(conn, ...)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from config import settings

_SCHEMA_PATH: Path = Path(__file__).parent / "schema.sql"


# --------------------------------------------------------------------- #
# Connection layer
# --------------------------------------------------------------------- #
def _open(path: Path) -> sqlite3.Connection:
    """Low-level open. Sets PRAGMAs every connection because connection-
    level PRAGMAs (`foreign_keys`, `busy_timeout`) do not persist; the
    file-level ones (`journal_mode=WAL`) are no-ops after the first run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        path,
        isolation_level=None,           # autocommit; callers manage txns
        check_same_thread=False,        # FastAPI worker threads share OK
    )
    conn.row_factory = sqlite3.Row      # dict-like rows in helpers
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


@contextmanager
def get_conn(path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Context-managed connection. Use this in 99% of call sites.

    Note: sqlite3.Connection's built-in `__enter__/__exit__` commits or
    rolls back but does NOT close the connection — surprising and a
    known footgun. This wrapper closes explicitly on exit.
    """
    db_path = Path(path) if path else settings.STATE_DB_PATH
    conn = _open(db_path)
    try:
        yield conn
    finally:
        conn.close()


def init_db(path: Path | str | None = None) -> None:
    """Apply `schema.sql`. Call once at process startup.

    Idempotent (the schema uses `IF NOT EXISTS` everywhere). Re-running
    is safe but wasteful — don't call this on the hot path.
    """
    with get_conn(path) as conn:
        conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------- #
# Helpers — hot paths only (Rule 2: no premature abstraction)
# --------------------------------------------------------------------- #
def _now_iso() -> str:
    """ISO-8601 UTC timestamp with second resolution — schema convention."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def upsert_ingested_document(
    conn: sqlite3.Connection,
    *,
    source_type: str,
    source_key: str,
    content_hash: str,
    chunk_count: int,
    ingested_at: str | None = None,
) -> None:
    """Insert or update a document record. One call per document, 5 loaders.

    Uses ON CONFLICT…DO UPDATE (UPSERT) so loaders can call this without
    first checking for existence — the (source_type, source_key) PK
    handles the conflict deterministically.
    """
    conn.execute(
        """
        INSERT INTO ingested_documents
            (source_type, source_key, content_hash, ingested_at, chunk_count)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(source_type, source_key) DO UPDATE SET
            content_hash = excluded.content_hash,
            ingested_at  = excluded.ingested_at,
            chunk_count  = excluded.chunk_count
        """,
        (
            source_type,
            source_key,
            content_hash,
            ingested_at or _now_iso(),
            chunk_count,
        ),
    )


def get_chunk_context(
    conn: sqlite3.Connection,
    *,
    content_hash: str,
    llm_model_version: str,
) -> str | None:
    """Return cached situating context, or None on miss.

    Called once per chunk in the ingestion loop — see §4.8. A miss
    triggers an LLM call and a subsequent `put_chunk_context`.
    """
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
    generated_at: str | None = None,
) -> None:
    """Cache an LLM-generated situating context.

    INSERT OR REPLACE because a model upgrade may regenerate a context
    for the same (content_hash, llm_model_version) — overwriting with
    the newer value is the right behavior.
    """
    conn.execute(
        """
        INSERT OR REPLACE INTO chunk_contexts
            (content_hash, llm_model_version, situating_context, generated_at)
        VALUES (?, ?, ?, ?)
        """,
        (
            content_hash,
            llm_model_version,
            situating_context,
            generated_at or _now_iso(),
        ),
    )
