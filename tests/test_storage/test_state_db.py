"""Tests for storage.state_db — connector + 3 hot-path helpers.

Tests verify the contract that loaders and the tracer rely on (Rule 9):
  * init_db produces the schema exactly once and is safe to re-run
  * connection PRAGMAs match what the rest of the system assumes
  * UPSERTs collapse to one row per PK (no silent duplicate accumulation)
  * The contextual-retrieval cache invalidates correctly on model upgrade

Each docstring explains *why* the assertion matters — what breaks
downstream if the behavior ever drifts. A test that can't fail when the
underlying intent changes is wrong.
"""
from __future__ import annotations

import pytest

from storage import state_db


@pytest.fixture
def db_conn(tmp_path):
    """Fresh DB in tmp_path with schema applied; yields an open connection.

    NOTE: this fixture invokes `init_db` exactly once.
    `test_init_db_idempotent_across_three_calls` relies on that — it adds
    two more explicit calls to reach the required count of three.
    """
    db_path = tmp_path / "state.db"
    state_db.init_db(db_path)
    with state_db.get_conn(db_path) as conn:
        yield conn


# --------------------------------------------------------------------- #
# 1. init_db creates the file and all four tables
# --------------------------------------------------------------------- #
def test_init_db_creates_file_and_all_tables(db_conn, tmp_path):
    """The DB file must exist on disk and contain exactly the four tables
    defined in schema.sql. If any one is missing, loaders, the tracer, or
    the /feedback handler will hit "no such table" at runtime — a class
    of bug that should never reach production.
    """
    assert (tmp_path / "state.db").exists(), "init_db did not create the file"

    rows = db_conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
        "ORDER BY name"
    ).fetchall()
    assert {r["name"] for r in rows} == {
        "chunk_contexts",
        "ingested_documents",
        "query_log",
        "traces",
    }


# --------------------------------------------------------------------- #
# 2. PRAGMAs are set on every connection
# --------------------------------------------------------------------- #
def test_pragmas_set_on_connection(db_conn):
    """The four PRAGMAs in _open() are non-decorative:
      * WAL              → concurrent read-while-write (tracer writes while
                            loader reads); without it, ingestion blocks
                            request serving.
      * synchronous=NORMAL → safe pair for WAL (FULL is overkill, OFF risks
                              corruption on power loss).
      * foreign_keys=ON  → cheap, future-proofs FK additions.
      * busy_timeout=5ms → avoids SQLITE_BUSY on transient lock contention
                            (we tolerate a 5s wait over a hard failure).

    If any one drifts, a class of concurrency or integrity bug becomes
    possible. This test pins the contract.
    """
    assert db_conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert db_conn.execute("PRAGMA synchronous").fetchone()[0] == 1   # NORMAL
    assert db_conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1  # ON
    assert db_conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000


# --------------------------------------------------------------------- #
# 3. upsert_ingested_document inserts, then updates in-place on PK conflict
# --------------------------------------------------------------------- #
def test_upsert_ingested_document_inserts_then_updates_in_place(db_conn):
    """Re-ingesting the same source with new content must overwrite the
    existing row, not append. If this regresses, every re-ingestion grows
    the table linearly and the §4.12 startup consistency check
    (SUM(chunk_count) == chroma.count) breaks immediately.
    """
    state_db.upsert_ingested_document(
        db_conn,
        source_type="docs",
        source_key="transformers/bert.md",
        content_hash="hash_v1",
        chunk_count=5,
    )
    row = db_conn.execute("SELECT * FROM ingested_documents").fetchone()
    assert row["content_hash"] == "hash_v1"
    assert row["chunk_count"] == 5

    # Same PK (source_type, source_key), new hash + count
    state_db.upsert_ingested_document(
        db_conn,
        source_type="docs",
        source_key="transformers/bert.md",
        content_hash="hash_v2",
        chunk_count=12,
    )
    rows = db_conn.execute("SELECT * FROM ingested_documents").fetchall()
    assert len(rows) == 1, "upsert appended instead of replacing in place"
    assert rows[0]["content_hash"] == "hash_v2"
    assert rows[0]["chunk_count"] == 12


# --------------------------------------------------------------------- #
# 4. get_chunk_context returns None when nothing is cached
# --------------------------------------------------------------------- #
def test_get_chunk_context_returns_none_on_miss(db_conn):
    """The contextual-retrieval cache signals "miss" as None — the
    ingestion loop checks `is None` to decide whether to make the LLM
    call. If a miss ever returned "" or raised, the loop logic breaks.
    """
    assert state_db.get_chunk_context(
        db_conn,
        content_hash="never_seen",
        llm_model_version="gemini-1.5-flash",
    ) is None


# --------------------------------------------------------------------- #
# 5. put + get round-trip (the cache-hit happy path)
# --------------------------------------------------------------------- #
def test_put_chunk_context_round_trips(db_conn):
    """A put followed by a get with the same (hash, model_version) must
    return the exact context string. This is the entire reason the cache
    exists — re-ingestion of unchanged chunks must cost zero LLM calls
    (§4.8 budget assumption).
    """
    state_db.put_chunk_context(
        db_conn,
        content_hash="h1",
        llm_model_version="gemini-1.5-flash-002",
        situating_context="This chunk describes BERT fine-tuning.",
    )
    assert state_db.get_chunk_context(
        db_conn,
        content_hash="h1",
        llm_model_version="gemini-1.5-flash-002",
    ) == "This chunk describes BERT fine-tuning."


# --------------------------------------------------------------------- #
# 6. put_chunk_context replaces on conflict (no row accumulation)
# --------------------------------------------------------------------- #
def test_put_chunk_context_replaces_on_conflict(db_conn):
    """Two puts with the same PK must collapse to one row holding the
    latest value. If REPLACE silently became INSERT, chunk_contexts would
    grow unbounded and get_chunk_context's single-row assumption would
    return arbitrary values across calls.
    """
    state_db.put_chunk_context(
        db_conn,
        content_hash="h1",
        llm_model_version="gemini-1.5-flash-002",
        situating_context="original",
    )
    state_db.put_chunk_context(
        db_conn,
        content_hash="h1",
        llm_model_version="gemini-1.5-flash-002",
        situating_context="replaced",
    )

    count = db_conn.execute(
        "SELECT COUNT(*) FROM chunk_contexts "
        "WHERE content_hash=? AND llm_model_version=?",
        ("h1", "gemini-1.5-flash-002"),
    ).fetchone()[0]
    assert count == 1, "REPLACE-on-conflict failed; rows accumulated"

    assert state_db.get_chunk_context(
        db_conn,
        content_hash="h1",
        llm_model_version="gemini-1.5-flash-002",
    ) == "replaced"


# --------------------------------------------------------------------- #
# 7. Cache invalidates on a different model version
# --------------------------------------------------------------------- #
def test_chunk_context_cache_miss_on_different_model_version(db_conn):
    """A model upgrade must invalidate cached contexts automatically —
    that's the entire reason `llm_model_version` is in the composite PK.
    Without this, an upgrade would silently serve stale contexts
    generated by the old model.
    """
    state_db.put_chunk_context(
        db_conn,
        content_hash="h1",
        llm_model_version="gemini-1.5-flash-002",
        situating_context="context generated by old model",
    )
    assert state_db.get_chunk_context(
        db_conn,
        content_hash="h1",
        llm_model_version="gemini-2.0-flash",
    ) is None


# --------------------------------------------------------------------- #
# 8. init_db is idempotent across three calls
# --------------------------------------------------------------------- #
def test_init_db_idempotent_across_three_calls(db_conn, tmp_path):
    """schema.sql is applied on every process startup. If `IF NOT EXISTS`
    were missing from any statement, the second startup would crash —
    the service would refuse to come up after the first ingestion run.

    The db_conn fixture has invoked init_db once already; we add two more
    explicit calls below for the required total of three.
    """
    db_path = tmp_path / "state.db"
    state_db.init_db(db_path)  # call 2
    state_db.init_db(db_path)  # call 3

    rows = db_conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    assert {r["name"] for r in rows} == {
        "chunk_contexts",
        "ingested_documents",
        "query_log",
        "traces",
    }
