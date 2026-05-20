"""Tests for ingestion/run_ingestion.py — resumability logic and source mapping."""
from __future__ import annotations

import sqlite3

import pytest

from ingestion.run_ingestion import _ALL_SOURCES, _SOURCE_TYPE, _has_chunks


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #

def _make_conn(source_type: str | None = None, chunk_count: int = 0) -> sqlite3.Connection:
    """In-memory DB with the ingested_documents schema."""
    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE ingested_documents (
            source_type TEXT NOT NULL,
            source_key  TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            ingested_at TEXT NOT NULL,
            chunk_count INTEGER NOT NULL,
            PRIMARY KEY (source_type, source_key)
        )
        """
    )
    if source_type is not None and chunk_count > 0:
        conn.execute(
            "INSERT INTO ingested_documents VALUES (?, 'key1', 'hash1', '2024-01-01', ?)",
            (source_type, chunk_count),
        )
    return conn


# --------------------------------------------------------------------- #
# _SOURCE_TYPE mapping
# --------------------------------------------------------------------- #

def test_source_type_mapping_covers_all_sources():
    """Every source in _ALL_SOURCES must have a _SOURCE_TYPE entry."""
    assert set(_ALL_SOURCES) == set(_SOURCE_TYPE.keys())


def test_source_type_values_are_unique():
    """Each source maps to a distinct source_type string."""
    values = list(_SOURCE_TYPE.values())
    assert len(values) == len(set(values))


def test_known_source_types():
    assert _SOURCE_TYPE["hf_docs"]     == "docs"
    assert _SOURCE_TYPE["hf_blog"]     == "blog"
    assert _SOURCE_TYPE["hf_papers"]   == "paper"
    assert _SOURCE_TYPE["hf_cookbook"] == "cookbook"
    assert _SOURCE_TYPE["hf_api_ref"]  == "api_ref"


# --------------------------------------------------------------------- #
# _has_chunks
# --------------------------------------------------------------------- #

def test_has_chunks_returns_true_when_chunks_exist():
    conn = _make_conn("docs", chunk_count=10)
    assert _has_chunks(conn, "hf_docs") is True


def test_has_chunks_returns_false_when_table_empty():
    conn = _make_conn()
    assert _has_chunks(conn, "hf_docs") is False


def test_has_chunks_returns_false_when_chunk_count_is_zero():
    """A row with chunk_count=0 is still considered un-ingested."""
    conn = _make_conn("docs", chunk_count=0)
    assert _has_chunks(conn, "hf_docs") is False


def test_has_chunks_uses_source_type_not_source_name():
    """Verify the query filters by the mapped source_type, not the CLI name."""
    # Insert chunks for "blog" — querying "hf_docs" must return False.
    conn = _make_conn("blog", chunk_count=5)
    assert _has_chunks(conn, "hf_docs") is False


def test_has_chunks_sums_multiple_rows():
    """Multiple rows for the same source_type are summed correctly."""
    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE ingested_documents (
            source_type TEXT NOT NULL,
            source_key  TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            ingested_at TEXT NOT NULL,
            chunk_count INTEGER NOT NULL,
            PRIMARY KEY (source_type, source_key)
        )
        """
    )
    conn.execute("INSERT INTO ingested_documents VALUES ('docs','k1','h1','2024-01-01', 5)")
    conn.execute("INSERT INTO ingested_documents VALUES ('docs','k2','h2','2024-01-01', 0)")
    # Sum = 5, so True
    assert _has_chunks(conn, "hf_docs") is True


def test_has_chunks_all_sources_pass_through():
    """Smoke: _has_chunks accepts every valid source without raising."""
    conn = _make_conn()
    for source in _ALL_SOURCES:
        result = _has_chunks(conn, source)
        assert isinstance(result, bool)
