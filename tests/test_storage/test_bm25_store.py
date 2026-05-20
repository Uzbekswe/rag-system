"""Tests for storage.bm25_store — §4.12 wrapper + §5.3 retrieve contract.

`bm25s` is mocked at sys.modules level so tests run with zero install
overhead. The docs.json side-channel is real (uses tmp_path), giving
genuine round-trip coverage of the persistence layer.

Each test pins one invariant with a Rule-9 docstring stating what breaks
downstream if the behavior drifts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# CRITICAL: mock before importing storage.bm25_store. Otherwise the
# top-level `import bm25s` would fail in the test venv.
sys.modules["bm25s"] = MagicMock()

import pytest  # noqa: E402

from config import settings  # noqa: E402
from storage.bm25_store import BM25Store, get_bm25_store  # noqa: E402


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #
def _make_mock_bm25s():
    """Build a bm25s mock that supports the wrapper's call sites.

    Returns (bm25s_mock, retriever_mock). The retriever returned by
    `bm25s.BM25()` AND `bm25s.BM25.load(...)` is the same instance so
    tests can configure it once.
    """
    bm25s_mock = MagicMock(name="bm25s")
    retriever_mock = MagicMock(name="BM25 retriever")
    bm25s_mock.BM25.return_value = retriever_mock      # for BM25()
    bm25s_mock.BM25.load.return_value = retriever_mock  # for BM25.load(...)
    bm25s_mock.tokenize.return_value = MagicMock(name="tokens")
    return bm25s_mock, retriever_mock


@pytest.fixture(autouse=True)
def _reset_singleton():
    """Clear the get_bm25_store cache between tests."""
    get_bm25_store.cache_clear()
    yield
    get_bm25_store.cache_clear()


# ===================================================================== #
# Initialization
# ===================================================================== #
def test_init_creates_persistence_dir(tmp_path):
    """The bm25 dir must exist before bm25s tries to read/write into it.
    Without this, first-run on a fresh checkout fails with a path error.
    """
    bm25s_mock, _ = _make_mock_bm25s()
    target = tmp_path / "bm25_subdir" / "index.parquet"
    assert not target.parent.exists()
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        BM25Store(index_path=target)
    assert target.parent.exists()


def test_init_uses_settings_default_when_unspecified(tmp_path, monkeypatch):
    """No-arg construction pulls path from `settings.BM25_INDEX_PATH`.
    Hardcoding the path would defeat env-var overrides.
    """
    bm25s_mock, _ = _make_mock_bm25s()
    monkeypatch.setattr(
        settings, "BM25_INDEX_PATH", tmp_path / "default_bm25" / "index.parquet"
    )
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store()
    assert store.dir == tmp_path / "default_bm25"


def test_init_with_empty_dir_starts_empty(tmp_path):
    """Fresh-checkout case: docs.json doesn't exist yet. Store should
    initialize empty without crashing, and `count()` returns 0.
    """
    bm25s_mock, _ = _make_mock_bm25s()
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "fresh" / "index.parquet")
    assert store.count() == 0
    # bm25s.BM25.load should NOT have been called — no existing index
    bm25s_mock.BM25.load.assert_not_called()


def test_init_loads_existing_docs_and_calls_bm25s_load(tmp_path):
    """When docs.json already exists, both the side-channel and the
    bm25s index must load. If we skip the bm25s load, the first query
    crashes with 'no retriever' from a non-empty store.
    """
    target_dir = tmp_path / "existing"
    target_dir.mkdir()
    docs = [
        {"id": "a", "document": "doc a", "metadata": {"source_type": "docs"}},
        {"id": "b", "document": "doc b", "metadata": {"source_type": "blog"}},
    ]
    (target_dir / "docs.json").write_text(json.dumps(docs))
    bm25s_mock, _ = _make_mock_bm25s()
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=target_dir / "index.parquet")
    assert store.count() == 2
    bm25s_mock.BM25.load.assert_called_once_with(str(target_dir))


# ===================================================================== #
# add_chunks — validation (Rule 12, fail loud)
# ===================================================================== #
def test_add_chunks_rejects_mismatched_list_lengths(tmp_path):
    """All three parallel lists must agree in length. Off-by-one would
    silently misalign chunks to metadata and corrupt all citations.
    """
    bm25s_mock, _ = _make_mock_bm25s()
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        with pytest.raises(ValueError, match="lengths must match"):
            store.add_chunks(ids=["a"], documents=["d1", "d2"], metadatas=[{}])


def test_add_chunks_rejects_empty_id(tmp_path):
    """An empty id can't index back from a retrieval result; catch early."""
    bm25s_mock, _ = _make_mock_bm25s()
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        with pytest.raises(ValueError, match="non-empty"):
            store.add_chunks(ids=["a", ""], documents=["d", "d"], metadatas=[{}, {}])


def test_add_chunks_rejects_duplicate_ids_in_batch(tmp_path):
    """Within one batch, duplicate ids mean the side-channel order can't
    line up with the bm25s doc_index — index_lookup would return stale rows.
    """
    bm25s_mock, _ = _make_mock_bm25s()
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        with pytest.raises(ValueError, match="duplicate ids"):
            store.add_chunks(ids=["a", "a"], documents=["d", "d"], metadatas=[{}, {}])


def test_add_chunks_rejects_collision_with_existing_ids(tmp_path):
    """If a chunk_id already exists in the index, the caller skipped
    `delete_by_source` (the §4.9 L1 contract). Fail loud — a silent
    overwrite would produce two divergent rows for the same chunk_id.
    """
    bm25s_mock, _ = _make_mock_bm25s()
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        store.add_chunks(ids=["a"], documents=["d1"], metadatas=[{}])
        with pytest.raises(ValueError, match="already present"):
            store.add_chunks(ids=["a"], documents=["d2"], metadatas=[{}])


def test_add_chunks_empty_batch_is_noop(tmp_path):
    """Empty add must not raise and must not invoke bm25s. Loaders may
    produce zero new chunks if everything dedup'd.
    """
    bm25s_mock, retriever = _make_mock_bm25s()
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        store.add_chunks(ids=[], documents=[], metadatas=[])
    bm25s_mock.BM25.assert_not_called()
    retriever.save.assert_not_called()


# ===================================================================== #
# add_chunks — happy paths
# ===================================================================== #
def test_add_chunks_persists_docs_json_and_calls_bm25s_save(tmp_path):
    """Both the side-channel JSON and the bm25s index must hit disk.
    If either is skipped, the store can't reload after a restart.
    """
    bm25s_mock, retriever = _make_mock_bm25s()
    target_dir = tmp_path / "persist"
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=target_dir / "index.parquet")
        store.add_chunks(
            ids=["a1", "a2"],
            documents=["doc a1", "doc a2"],
            metadatas=[{"src": "x"}, {"src": "y"}],
        )

    # docs.json round-trip
    written = json.loads((target_dir / "docs.json").read_text())
    assert [d["id"] for d in written] == ["a1", "a2"]
    assert written[0]["document"] == "doc a1"
    assert written[0]["metadata"] == {"src": "x"}

    # bm25s save called against the dir
    retriever.save.assert_called_once_with(str(target_dir))


def test_add_chunks_tokenizes_with_stemming_disabled(tmp_path):
    """Technical content (`Trainer`, `gradient_checkpointing_enable`)
    breaks under English stemming — `Trainer` ≠ "train". The tokenize
    call must pass `stemmer=None` or queries silently lose precision.
    """
    bm25s_mock, _ = _make_mock_bm25s()
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        store.add_chunks(ids=["a"], documents=["doc"], metadatas=[{}])
    _, kwargs = bm25s_mock.tokenize.call_args
    assert kwargs.get("stemmer") is None


# ===================================================================== #
# count
# ===================================================================== #
def test_count_reflects_added_chunks(tmp_path):
    """§4.12 consistency check compares bm25.count to state_db sum and
    chroma.count. If count lies, /ready returns 503 falsely.
    """
    bm25s_mock, _ = _make_mock_bm25s()
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        assert store.count() == 0
        store.add_chunks(
            ids=["a", "b", "c"],
            documents=["1", "2", "3"],
            metadatas=[{}, {}, {}],
        )
        assert store.count() == 3


# ===================================================================== #
# delete_by_source
# ===================================================================== #
def test_delete_by_source_removes_matching_and_returns_count(tmp_path):
    """L1 dedup re-ingestion path: caller needs to log how many chunks
    were dropped before adding the new version.
    """
    bm25s_mock, _ = _make_mock_bm25s()
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        store.add_chunks(
            ids=["a", "b", "c"],
            documents=["d1", "d2", "d3"],
            metadatas=[
                {"source_type": "docs", "source_key": "k1"},
                {"source_type": "docs", "source_key": "k1"},
                {"source_type": "blog", "source_key": "k2"},
            ],
        )
        removed = store.delete_by_source("docs", "k1")
    assert removed == 2
    assert store.count() == 1


def test_delete_by_source_no_match_returns_zero_and_skips_persist(tmp_path):
    """Avoid the expensive rebuild + re-save when there's nothing to
    delete (common on first-time ingestion of every doc).
    """
    bm25s_mock, retriever = _make_mock_bm25s()
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        store.add_chunks(ids=["a"], documents=["d"], metadatas=[{"source_type": "docs"}])
        retriever.save.reset_mock()
        removed = store.delete_by_source("blog", "nonexistent")
    assert removed == 0
    retriever.save.assert_not_called()


# ===================================================================== #
# query
# ===================================================================== #
def test_query_empty_index_returns_empty_list(tmp_path):
    """A fresh store has no retriever — `query()` must not crash, just
    return []. Otherwise the retrieval pipeline crashes on cold-start.
    """
    bm25s_mock, _ = _make_mock_bm25s()
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        assert store.query("anything", n_results=5) == []


def test_query_returns_score_field_not_distance(tmp_path):
    """BM25 returns relevance scores (higher = better); cosine returns
    distances (lower = better). Field names MUST differ so the §5.4
    fusion step can't silently use the wrong direction.
    """
    bm25s_mock, retriever = _make_mock_bm25s()
    retriever.retrieve.return_value = ([[0]], [[7.5]])
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        store.add_chunks(ids=["a"], documents=["d"], metadatas=[{}])
        result = store.query("q", n_results=1)
    assert result[0]["score"] == 7.5
    assert "distance" not in result[0]


def test_query_returns_top_k_unfiltered(tmp_path):
    """Default path: no filter, return n_results in score-descending
    order (bm25s returns them sorted).
    """
    bm25s_mock, retriever = _make_mock_bm25s()
    # Mock returns 3 results in descending score order
    retriever.retrieve.return_value = ([[2, 0, 1]], [[9.0, 5.0, 3.0]])
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        store.add_chunks(
            ids=["i0", "i1", "i2"],
            documents=["d0", "d1", "d2"],
            metadatas=[{}, {}, {}],
        )
        results = store.query("q", n_results=3)
    assert [r["id"] for r in results] == ["i2", "i0", "i1"]
    assert [r["score"] for r in results] == [9.0, 5.0, 3.0]


def test_query_post_filter_drops_non_matching_metadata(tmp_path):
    """§5.6 metadata filter: when `where=` is set, only results matching
    every key-value pair in `where` are returned. Without this, the
    router's `api_lookup` pre-filter is meaningless.
    """
    bm25s_mock, retriever = _make_mock_bm25s()
    # Mock returns all 3 docs; post-filter should drop the 'blog' one
    retriever.retrieve.return_value = ([[0, 1, 2]], [[9.0, 8.0, 7.0]])
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        store.add_chunks(
            ids=["i0", "i1", "i2"],
            documents=["d0", "d1", "d2"],
            metadatas=[
                {"source_type": "docs"},
                {"source_type": "blog"},
                {"source_type": "docs"},
            ],
        )
        results = store.query("q", n_results=5, where={"source_type": "docs"})
    assert [r["id"] for r in results] == ["i0", "i2"]


def test_query_over_fetches_when_where_is_set(tmp_path):
    """With a filter, the wrapper requests ×5 results from bm25s to give
    the post-filter material to work with. If we requested exactly
    n_results, a restrictive filter would return ~0 hits.
    """
    bm25s_mock, retriever = _make_mock_bm25s()
    retriever.retrieve.return_value = ([[]], [[]])  # we only care about k
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        store = BM25Store(index_path=tmp_path / "x" / "i.parquet")
        store.add_chunks(
            ids=[f"i{i}" for i in range(100)],
            documents=[f"d{i}" for i in range(100)],
            metadatas=[{} for _ in range(100)],
        )
        retriever.retrieve.reset_mock()
        store.query("q", n_results=5, where={"source_type": "docs"})
    _, kwargs = retriever.retrieve.call_args
    assert kwargs["k"] == 25  # 5 * 5 over-fetch


# ===================================================================== #
# Singleton
# ===================================================================== #
def test_get_bm25_store_returns_cached_singleton(tmp_path, monkeypatch):
    """Loading the index from disk is the §4.12 perf-sensitive path
    (<500ms). Repeated `get_bm25_store()` calls must NOT reload it.
    """
    bm25s_mock, _ = _make_mock_bm25s()
    monkeypatch.setattr(
        settings, "BM25_INDEX_PATH", tmp_path / "singleton" / "index.parquet"
    )
    with patch("storage.bm25_store.bm25s", bm25s_mock):
        a = get_bm25_store()
        b = get_bm25_store()
    assert a is b
