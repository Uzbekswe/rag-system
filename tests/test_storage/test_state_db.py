"""Tests for storage/state_db.py — 8 tests, all using tmp_path fixture."""

from __future__ import annotations

import sqlite3

import pytest

from storage.state_db import (
    get_chunk_context,
    get_conn,
    init_db,
    put_chunk_context,
    upsert_ingested_document,
)

EXPECTED_TABLES = {
    "chunk_contexts",
    "etag_cache",
    "ingested_documents",
    "query_log",
    "traces",
}


# ---------------------------------------------------------------------------
# T1: init_db creates file and all 5 tables
# ---------------------------------------------------------------------------

def test_t1_init_db_creates_file_and_tables(tmp_path):
    db = str(tmp_path / "state.db")
    init_db(db)
    assert (tmp_path / "state.db").exists()

    conn = sqlite3.connect(db)
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    conn.close()

    assert EXPECTED_TABLES.issubset(tables), (
        f"Missing tables: {EXPECTED_TABLES - tables}"
    )


# ---------------------------------------------------------------------------
# T2: all 4 PRAGMAs set correctly
# ---------------------------------------------------------------------------

def test_t2_pragmas_set_correctly(tmp_path):
    db = str(tmp_path / "state.db")
    init_db(db)

    with get_conn(db) as conn:
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        busy = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        sync = conn.execute("PRAGMA synchronous").fetchone()[0]

    assert journal == "wal", f"expected 'wal', got '{journal}'"
    assert fk == 1, f"expected foreign_keys=1, got {fk}"
    assert busy == 5000, f"expected busy_timeout=5000, got {busy}"
    # synchronous=NORMAL → value 1
    assert sync == 1, f"expected synchronous=1 (NORMAL), got {sync}"


# ---------------------------------------------------------------------------
# T3: init_db is idempotent (call 3 times, no error)
# ---------------------------------------------------------------------------

def test_t3_init_db_idempotent(tmp_path):
    db = str(tmp_path / "state.db")
    init_db(db)
    init_db(db)
    init_db(db)

    conn = sqlite3.connect(db)
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    conn.close()
    assert EXPECTED_TABLES.issubset(tables)


# ---------------------------------------------------------------------------
# T4: get_chunk_context returns None on cache miss
# ---------------------------------------------------------------------------

def test_t4_get_chunk_context_miss(tmp_path):
    db = str(tmp_path / "state.db")
    init_db(db)

    with get_conn(db) as conn:
        result = get_chunk_context(
            conn, content_hash="nonexistent", llm_model_version="qwen2.5"
        )
    assert result is None


# ---------------------------------------------------------------------------
# T5: put_chunk_context → get_chunk_context round-trip
# ---------------------------------------------------------------------------

def test_t5_round_trip(tmp_path):
    db = str(tmp_path / "state.db")
    init_db(db)

    with get_conn(db) as conn:
        put_chunk_context(
            conn,
            content_hash="abc123",
            llm_model_version="qwen2.5",
            situating_context="This chunk explains BERT tokenization.",
        )
        result = get_chunk_context(
            conn, content_hash="abc123", llm_model_version="qwen2.5"
        )

    assert result == "This chunk explains BERT tokenization."


# ---------------------------------------------------------------------------
# T6: put_chunk_context REPLACE on conflict — no duplicate rows
# ---------------------------------------------------------------------------

def test_t6_put_chunk_context_replace_on_conflict(tmp_path):
    db = str(tmp_path / "state.db")
    init_db(db)

    with get_conn(db) as conn:
        put_chunk_context(
            conn,
            content_hash="abc123",
            llm_model_version="qwen2.5",
            situating_context="first",
        )
        put_chunk_context(
            conn,
            content_hash="abc123",
            llm_model_version="qwen2.5",
            situating_context="second",
        )

        count = conn.execute(
            "SELECT COUNT(*) FROM chunk_contexts WHERE content_hash='abc123'"
        ).fetchone()[0]
        value = get_chunk_context(
            conn, content_hash="abc123", llm_model_version="qwen2.5"
        )

    assert count == 1, f"expected 1 row, got {count}"
    assert value == "second"


# ---------------------------------------------------------------------------
# T7: cache miss on different llm_model_version
# ---------------------------------------------------------------------------

def test_t7_cache_miss_different_model_version(tmp_path):
    db = str(tmp_path / "state.db")
    init_db(db)

    with get_conn(db) as conn:
        put_chunk_context(
            conn,
            content_hash="abc123",
            llm_model_version="qwen2.5-7b",
            situating_context="context for qwen",
        )
        result = get_chunk_context(
            conn, content_hash="abc123", llm_model_version="gemini-1.5-flash"
        )

    assert result is None


# ---------------------------------------------------------------------------
# T8: upsert_ingested_document — insert then update on PK conflict
# ---------------------------------------------------------------------------

def test_t8_upsert_ingested_document(tmp_path):
    db = str(tmp_path / "state.db")
    init_db(db)

    with get_conn(db) as conn:
        # Initial insert
        upsert_ingested_document(
            conn,
            source_type="docs",
            source_key="transformers/bert.md",
            content_hash="hash_v1",
            chunk_count=10,
        )
        row = conn.execute(
            "SELECT * FROM ingested_documents WHERE source_key='transformers/bert.md'"
        ).fetchone()
        assert row["content_hash"] == "hash_v1"
        assert row["chunk_count"] == 10

        # Update on same PK
        upsert_ingested_document(
            conn,
            source_type="docs",
            source_key="transformers/bert.md",
            content_hash="hash_v2",
            chunk_count=12,
        )
        rows = conn.execute(
            "SELECT * FROM ingested_documents WHERE source_key='transformers/bert.md'"
        ).fetchall()
        assert len(rows) == 1, f"expected 1 row, got {len(rows)}"
        assert rows[0]["content_hash"] == "hash_v2"
        assert rows[0]["chunk_count"] == 12
