"""Tests for ingestion.dedup — three-level dedup per §4.9.

  * L1 helpers use a real SQLite tmp_path DB (same fixture style as
    test_state_db.py — schema applied via state_db.init_db).
  * L1 cleanup uses MagicMock stores — no real Chroma/bm25 needed.
  * L2 ChunkDeduper is pure Python — no fixtures.
  * L3 simhash uses the real `simhash` package (verified canonical at 2.1.2).

Each test pins one invariant with a Rule-9 docstring stating what
breaks downstream if the behavior drifts.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from ingestion.dedup import (
    ChunkDeduper,
    chunk_hash,
    cleanup_stale_chunks,
    compute_simhash,
    doc_hash,
    doc_needs_ingestion,
    hamming_distance,
)
from storage import state_db


# --------------------------------------------------------------------- #
# Fixture — real SQLite DB for L1 tests
# --------------------------------------------------------------------- #
@pytest.fixture
def db_conn(tmp_path):
    db_path = tmp_path / "state.db"
    state_db.init_db(db_path)
    with state_db.get_conn(db_path) as conn:
        yield conn


# ===================================================================== #
# L1 — doc_hash utility
# ===================================================================== #
def test_doc_hash_is_md5_hex():
    """§4.9 L1 specifies MD5. If we change algorithms, every previously
    ingested document's hash drifts and the entire corpus looks "changed"
    on next ingestion — triggering a full re-ingest of every source.
    """
    h = doc_hash("hello world")
    assert h == "5eb63bbbe01eeed093cb22bb8f5acdc3"  # known MD5
    assert len(h) == 32


def test_doc_hash_deterministic():
    """Same input → same hash, always. Determinism is the foundation of
    L1 dedup; flaky hashes mean every re-ingestion wastes a full pass.
    """
    assert doc_hash("abc") == doc_hash("abc")


# ===================================================================== #
# L1 — doc_needs_ingestion decision matrix
# ===================================================================== #
def test_doc_needs_ingestion_new_source_returns_true_false(db_conn):
    """Unknown (source_type, source_key) → (True, False): a fresh ingest
    with nothing to clean up. If we ever returned True/True here, we'd
    do a needless cleanup round-trip on every new doc.
    """
    needs, cleanup = doc_needs_ingestion(
        db_conn, source_type="docs", source_key="new.md", content_hash="h1",
    )
    assert (needs, cleanup) == (True, False)


def test_doc_needs_ingestion_unchanged_returns_false_false(db_conn):
    """Same source_key + same content_hash → (False, False): skip entirely.
    This is the cache-hit path that makes incremental ingestion cheap.
    Regression here = re-ingesting every doc on every run.
    """
    state_db.upsert_ingested_document(
        db_conn, source_type="docs", source_key="x.md",
        content_hash="hash_a", chunk_count=5,
    )
    needs, cleanup = doc_needs_ingestion(
        db_conn, source_type="docs", source_key="x.md", content_hash="hash_a",
    )
    assert (needs, cleanup) == (False, False)


def test_doc_needs_ingestion_changed_returns_true_true(db_conn):
    """Same source_key + different content_hash → (True, True): the doc
    was updated upstream; old chunks are stale. Without the cleanup
    signal, old + new chunks coexist in the index and citations point
    to wrong text.
    """
    state_db.upsert_ingested_document(
        db_conn, source_type="docs", source_key="x.md",
        content_hash="hash_old", chunk_count=5,
    )
    needs, cleanup = doc_needs_ingestion(
        db_conn, source_type="docs", source_key="x.md", content_hash="hash_new",
    )
    assert (needs, cleanup) == (True, True)


# ===================================================================== #
# L1 — cleanup_stale_chunks
# ===================================================================== #
def test_cleanup_stale_chunks_calls_both_stores_and_returns_count():
    """Cleanup must hit BOTH stores. If only one is cleared, the §4.12
    consistency check fails on next startup and /ready returns 503.
    """
    chroma = MagicMock()
    chroma.delete_by_source.return_value = 5
    bm25 = MagicMock()
    bm25.delete_by_source.return_value = 5

    removed = cleanup_stale_chunks(
        chroma, bm25, source_type="docs", source_key="x.md",
    )
    assert removed == 5
    chroma.delete_by_source.assert_called_once_with("docs", "x.md")
    bm25.delete_by_source.assert_called_once_with("docs", "x.md")


def test_cleanup_stale_chunks_raises_on_count_drift():
    """If chroma and bm25 disagree on count, a previous ingestion died
    halfway and the indexes are inconsistent. Halt loud rather than
    silently proceeding into corrupted retrieval (Rule 12).
    """
    chroma = MagicMock()
    chroma.delete_by_source.return_value = 5
    bm25 = MagicMock()
    bm25.delete_by_source.return_value = 3  # drift

    with pytest.raises(RuntimeError, match="count mismatch"):
        cleanup_stale_chunks(
            chroma, bm25, source_type="docs", source_key="x.md",
        )


# ===================================================================== #
# L2 — chunk_hash utility
# ===================================================================== #
def test_chunk_hash_is_sha256_hex():
    """SHA-256 has wider range than MD5 (used at L1) — important here
    because L2 keys per CHUNK, not per document, so collision probability
    matters more.
    """
    h = chunk_hash("hello")
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


# ===================================================================== #
# L2 — ChunkDeduper
# ===================================================================== #
def test_first_chunk_with_unseen_content_is_kept():
    """First time we see a content hash, the chunk is unique → keep it.
    If we ever returned False here, the entire corpus would be dropped
    as "duplicates of nothing".
    """
    d = ChunkDeduper()
    assert d.check("hash_a", "chunk_1") is True


def test_duplicate_content_returns_false():
    """Second occurrence of same content → drop. Without this, a doc
    that repeats the same paragraph chunks it once per repetition,
    bloating the index and skewing retrieval scores.
    """
    d = ChunkDeduper()
    d.check("hash_a", "chunk_1")
    assert d.check("hash_a", "chunk_2") is False


def test_get_also_appears_lists_subsequent_dup_ids():
    """The first chunk's `also_appears_in` accumulates dup chunk_ids so
    retrieval can surface "this content also lives at X, Y". Without
    this pointer, the cross-source overlap signal is lost.
    """
    d = ChunkDeduper()
    d.check("hash_a", "chunk_1")
    d.check("hash_a", "chunk_2")
    d.check("hash_a", "chunk_3")
    assert d.get_also_appears("chunk_1") == ["chunk_2", "chunk_3"]


def test_get_also_appears_empty_for_chunk_with_no_dups():
    """A unique chunk's also_appears_in is []. Safe to call for any
    chunk_id (no KeyError) — keeps loader code simple.
    """
    d = ChunkDeduper()
    d.check("hash_a", "chunk_1")
    assert d.get_also_appears("chunk_1") == []


def test_get_also_appears_for_unknown_id_returns_empty_list():
    """Defensive: querying an id never seen returns [] rather than
    raising. The loader shouldn't have to guard.
    """
    d = ChunkDeduper()
    assert d.get_also_appears("never_seen") == []


def test_different_hashes_tracked_independently():
    """Two distinct content hashes maintain separate dup chains.
    Cross-contamination would mean unrelated chunks get mistakenly
    linked via also_appears_in.
    """
    d = ChunkDeduper()
    d.check("hash_a", "chunk_a1")
    d.check("hash_b", "chunk_b1")
    d.check("hash_a", "chunk_a2")
    d.check("hash_b", "chunk_b2")
    assert d.get_also_appears("chunk_a1") == ["chunk_a2"]
    assert d.get_also_appears("chunk_b1") == ["chunk_b2"]


# ===================================================================== #
# L3 — simhash + hamming distance
# ===================================================================== #
def test_compute_simhash_returns_int():
    """simhash is stored in ChunkMetadata.simhash (int | None). If we
    accidentally returned a Simhash object, JSON serialization fails.
    """
    h = compute_simhash("the quick brown fox")
    assert isinstance(h, int)


def test_compute_simhash_deterministic():
    """Same input → same simhash, always. Determinism makes the L3 cross-
    corpus pass reproducible.
    """
    assert compute_simhash("hello world") == compute_simhash("hello world")


def test_compute_simhash_differs_for_different_text():
    """Distinct text → distinct simhash (with overwhelming probability).
    If two unrelated chunks always hashed equal, the L3 near-dup flagger
    would scream at every pair.
    """
    a = compute_simhash("the quick brown fox jumps over the lazy dog")
    b = compute_simhash("completely unrelated content about machine learning")
    assert a != b


def test_hamming_distance_zero_for_identical_values():
    """Same hash → distance 0. Trivial but the building block for the
    Hamming<3 threshold check.
    """
    h = compute_simhash("anything")
    assert hamming_distance(h, h) == 0


def test_hamming_distance_smaller_for_near_duplicate_text():
    """Near-dup text → smaller Hamming distance than unrelated text.
    This is the directional property §4.9 L3 relies on; without it the
    <3 threshold is meaningless.
    """
    base = "Transformers is a Python library for natural language processing."
    near = "Transformers is a Python library for natural-language processing."  # punctuation tweak
    far = "Stocks rose three percent on better-than-expected earnings reports."

    d_near = hamming_distance(compute_simhash(base), compute_simhash(near))
    d_far = hamming_distance(compute_simhash(base), compute_simhash(far))
    assert d_near < d_far


def test_hamming_distance_xor_popcount_matches_simhash_object_distance():
    """The XOR-popcount shortcut must agree with the canonical simhash
    package's `.distance()` method. If we drifted from the library's
    notion of distance, the L3 threshold would be calibrated against
    one definition and applied against another.
    """
    from simhash import Simhash

    a = Simhash("foo bar baz qux")
    b = Simhash("foo bar baz QUUX")
    assert hamming_distance(a.value, b.value) == a.distance(b)
