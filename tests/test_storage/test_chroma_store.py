"""Tests for storage.chroma_store — §4.12 wrapper contract.

`chromadb` is mocked at sys.modules level so tests run with zero install
overhead. Each test pins one invariant with a Rule-9 docstring stating
what breaks downstream if the behavior drifts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# CRITICAL: mock before importing storage.chroma_store. Without this the
# top-level `import chromadb` would fail in the test venv.
sys.modules["chromadb"] = MagicMock()

import pytest  # noqa: E402

from config import settings  # noqa: E402
from storage.chroma_store import (  # noqa: E402
    ChromaStore,
    _serialize_metadata,
    get_chroma_store,
)


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #
def _make_mock_chromadb():
    """Build a (chromadb_mock, client_mock, collection_mock) triple.

    chromadb.PersistentClient(...) returns client_mock.
    client_mock.get_or_create_collection(...) returns collection_mock.
    """
    chromadb_mock = MagicMock(name="chromadb")
    client_mock = MagicMock(name="PersistentClient")
    collection_mock = MagicMock(name="Collection")
    chromadb_mock.PersistentClient.return_value = client_mock
    client_mock.get_or_create_collection.return_value = collection_mock
    return chromadb_mock, client_mock, collection_mock


@pytest.fixture(autouse=True)
def _reset_singleton():
    """Clear the get_chroma_store cache so tests don't leak instances."""
    get_chroma_store.cache_clear()
    yield
    get_chroma_store.cache_clear()


# ===================================================================== #
# _serialize_metadata helper (the trickiest piece)
# ===================================================================== #
def test_serialize_metadata_drops_none_values():
    """Chroma rejects None in metadata in some versions. Loaders produce
    Nones for unset source-specific fields (e.g. `arxiv_id` on a docs
    chunk). Drop them rather than crash at the Chroma boundary.
    """
    out = _serialize_metadata({"a": "keep", "b": None, "c": 1})
    assert out == {"a": "keep", "c": 1}


def test_serialize_metadata_json_encodes_lists():
    """`headings: ["H1", "H2"]` can't go to Chroma directly. JSON-encoding
    is lossless and round-trippable — caller can `json.loads()` to
    recover the original list when it needs to.
    """
    out = _serialize_metadata({"headings": ["H1", "H2"]})
    assert out == {"headings": '["H1", "H2"]'}
    assert json.loads(out["headings"]) == ["H1", "H2"]


def test_serialize_metadata_passes_primitives_unchanged():
    """str/int/float/bool flow through untouched. If we accidentally
    str()-everything, the type info needed for `where=` filters is lost
    and `where={"chunk_index": 5}` would silently match no rows.
    """
    out = _serialize_metadata({
        "name": "abc",
        "count": 42,
        "ratio": 0.5,
        "flag": True,
    })
    assert out == {"name": "abc", "count": 42, "ratio": 0.5, "flag": True}


# ===================================================================== #
# Initialization
# ===================================================================== #
def test_init_creates_persistence_dir(tmp_path):
    """The Chroma directory must exist before PersistentClient is called.
    Without this, first-run on a fresh checkout fails with a path error
    that's hard to diagnose.
    """
    cdb, _, _ = _make_mock_chromadb()
    target = tmp_path / "chroma_dir"
    assert not target.exists()
    with patch("storage.chroma_store.chromadb", cdb):
        ChromaStore(path=target)
    assert target.exists()


def test_init_uses_settings_defaults_when_unspecified(tmp_path, monkeypatch):
    """No-arg construction pulls path + collection from settings. If we
    hardcode either, env-var overrides become decorative.
    """
    cdb, _, _ = _make_mock_chromadb()
    # Point settings at a tmp dir so we don't pollute the real ./data
    monkeypatch.setattr(settings, "CHROMA_PATH", tmp_path / "default_chroma")
    with patch("storage.chroma_store.chromadb", cdb):
        store = ChromaStore()
    assert store.path == tmp_path / "default_chroma"
    assert store.collection_name == settings.CHROMA_COLLECTION


def test_collection_created_with_cosine_metric():
    """§5.3 specifies cosine similarity. If Chroma's default ever changes
    (it has historically been L2 vs. cosine), bge-m3's L2-normalized
    vectors would still 'work' but produce wrong rankings. Pin the metric.
    """
    cdb, client_mock, _ = _make_mock_chromadb()
    with patch("storage.chroma_store.chromadb", cdb):
        ChromaStore(path=Path("/tmp/x"))
    _, kwargs = client_mock.get_or_create_collection.call_args
    assert kwargs.get("metadata") == {"hnsw:space": "cosine"}


# ===================================================================== #
# add_chunks — validation
# ===================================================================== #
def test_add_chunks_rejects_mismatched_list_lengths(tmp_path):
    """All four parallel lists must agree in length. If they don't, the
    chunk-to-id mapping is undefined and Chroma's later error is much
    less useful than a clear pre-flight failure.
    """
    cdb, _, _ = _make_mock_chromadb()
    with patch("storage.chroma_store.chromadb", cdb):
        store = ChromaStore(path=tmp_path)
    with pytest.raises(ValueError, match="lengths must match"):
        store.add_chunks(
            ids=["a", "b"],
            documents=["doc1"],
            embeddings=[[0.1], [0.2]],
            metadatas=[{}, {}],
        )


def test_add_chunks_rejects_empty_id(tmp_path):
    """Chroma uses ids as primary keys; an empty id is meaningless. Catch
    at construction so a loader bug surfaces with a clear message.
    """
    cdb, _, _ = _make_mock_chromadb()
    with patch("storage.chroma_store.chromadb", cdb):
        store = ChromaStore(path=tmp_path)
    with pytest.raises(ValueError, match="non-empty"):
        store.add_chunks(
            ids=["a", ""],
            documents=["doc1", "doc2"],
            embeddings=[[0.1], [0.2]],
            metadatas=[{}, {}],
        )


def test_add_chunks_rejects_duplicate_ids_within_batch(tmp_path):
    """Two chunks with the same id within one batch means the second
    silently overwrites the first when Chroma processes them. Catch at
    the wrapper boundary instead.
    """
    cdb, _, _ = _make_mock_chromadb()
    with patch("storage.chroma_store.chromadb", cdb):
        store = ChromaStore(path=tmp_path)
    with pytest.raises(ValueError, match="duplicate ids"):
        store.add_chunks(
            ids=["a", "a"],
            documents=["d1", "d2"],
            embeddings=[[0.1], [0.2]],
            metadatas=[{}, {}],
        )


def test_add_chunks_empty_batch_is_noop(tmp_path):
    """`add_chunks(ids=[], ...)` should not raise and not call Chroma.
    Defensive for loaders that may produce zero new chunks (everything
    dedup'd, for example).
    """
    cdb, _, collection_mock = _make_mock_chromadb()
    with patch("storage.chroma_store.chromadb", cdb):
        store = ChromaStore(path=tmp_path)
        store.add_chunks(ids=[], documents=[], embeddings=[], metadatas=[])
    collection_mock.add.assert_not_called()


def test_add_chunks_happy_path_calls_collection_add(tmp_path):
    """Verify the wrapper forwards a valid batch to Chroma intact (after
    metadata serialization). Pins the parameter naming contract since
    Chroma's `collection.add` is keyword-only.
    """
    cdb, _, collection_mock = _make_mock_chromadb()
    with patch("storage.chroma_store.chromadb", cdb):
        store = ChromaStore(path=tmp_path)
        store.add_chunks(
            ids=["a1", "a2"],
            documents=["doc1", "doc2"],
            embeddings=[[0.1, 0.2], [0.3, 0.4]],
            metadatas=[{"src": "x"}, {"src": "y"}],
        )
    collection_mock.add.assert_called_once()
    _, kwargs = collection_mock.add.call_args
    assert kwargs["ids"] == ["a1", "a2"]
    assert kwargs["documents"] == ["doc1", "doc2"]
    assert kwargs["embeddings"] == [[0.1, 0.2], [0.3, 0.4]]
    assert kwargs["metadatas"] == [{"src": "x"}, {"src": "y"}]


def test_add_chunks_serializes_list_metadata_before_send(tmp_path):
    """List fields (e.g. `headings`, `referenced_images`) get JSON-encoded
    before Chroma sees them. If we forgot, Chroma would raise at write.
    """
    cdb, _, collection_mock = _make_mock_chromadb()
    with patch("storage.chroma_store.chromadb", cdb):
        store = ChromaStore(path=tmp_path)
        store.add_chunks(
            ids=["a1"],
            documents=["doc1"],
            embeddings=[[0.1]],
            metadatas=[{"headings": ["H1", "H2"], "code_languages": ["python"]}],
        )
    _, kwargs = collection_mock.add.call_args
    sent_meta = kwargs["metadatas"][0]
    assert sent_meta["headings"] == '["H1", "H2"]'
    assert sent_meta["code_languages"] == '["python"]'


# ===================================================================== #
# delete_by_source
# ===================================================================== #
def test_delete_by_source_returns_count_and_calls_delete(tmp_path):
    """L1 dedup (re-ingestion of changed doc) needs to log how many chunks
    were removed. Two round-trips is fine — this path is rare.
    """
    cdb, _, collection_mock = _make_mock_chromadb()
    collection_mock.get.return_value = {"ids": ["a1", "a2", "a3"]}
    with patch("storage.chroma_store.chromadb", cdb):
        store = ChromaStore(path=tmp_path)
        removed = store.delete_by_source("docs", "transformers/bert.md")
    assert removed == 3
    collection_mock.delete.assert_called_once_with(
        where={"source_type": "docs", "source_key": "transformers/bert.md"}
    )


def test_delete_by_source_zero_match_skips_delete(tmp_path):
    """If there's nothing to delete, don't call delete() at all — avoids
    a redundant round-trip on first-time ingestion (where every doc is
    new).
    """
    cdb, _, collection_mock = _make_mock_chromadb()
    collection_mock.get.return_value = {"ids": []}
    with patch("storage.chroma_store.chromadb", cdb):
        store = ChromaStore(path=tmp_path)
        removed = store.delete_by_source("docs", "transformers/new.md")
    assert removed == 0
    collection_mock.delete.assert_not_called()


# ===================================================================== #
# count
# ===================================================================== #
def test_count_passthroughs_to_collection(tmp_path):
    """§4.12 consistency check compares chroma.count() to state_db sum.
    If we wrap or cache the count incorrectly, the check would lie.
    """
    cdb, _, collection_mock = _make_mock_chromadb()
    collection_mock.count.return_value = 10_357
    with patch("storage.chroma_store.chromadb", cdb):
        store = ChromaStore(path=tmp_path)
        assert store.count() == 10_357


# ===================================================================== #
# query
# ===================================================================== #
def test_query_returns_flat_dict_list(tmp_path):
    """Chroma's native return shape is `{"ids": [[...]], ...}` (nested for
    multi-query). The wrapper flattens to `list[{id, document, metadata,
    distance}]` so retrieval-layer code reads naturally.
    """
    cdb, _, collection_mock = _make_mock_chromadb()
    collection_mock.query.return_value = {
        "ids": [["a", "b"]],
        "documents": [["doc_a", "doc_b"]],
        "metadatas": [[{"m": 1}, {"m": 2}]],
        "distances": [[0.1, 0.2]],
    }
    with patch("storage.chroma_store.chromadb", cdb):
        store = ChromaStore(path=tmp_path)
        results = store.query(embedding=[0.1, 0.2], n_results=2)
    assert results == [
        {"id": "a", "document": "doc_a", "metadata": {"m": 1}, "distance": 0.1},
        {"id": "b", "document": "doc_b", "metadata": {"m": 2}, "distance": 0.2},
    ]


def test_query_passes_where_filter_through(tmp_path):
    """Metadata pre-filter (§5.6) must reach Chroma untouched — that's
    how `api_lookup` queries restrict to api_ref+docs sources.
    """
    cdb, _, collection_mock = _make_mock_chromadb()
    collection_mock.query.return_value = {
        "ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]],
    }
    where = {"source_type": "api_ref"}
    with patch("storage.chroma_store.chromadb", cdb):
        store = ChromaStore(path=tmp_path)
        store.query(embedding=[0.1], n_results=5, where=where)
    _, kwargs = collection_mock.query.call_args
    assert kwargs["where"] == where


def test_query_wraps_single_embedding_in_list_for_chroma(tmp_path):
    """Chroma's `query_embeddings` is plural (supports batched queries).
    The wrapper accepts a single embedding and wraps it. If we ever pass
    the raw vector through, Chroma would interpret each float as its own
    query.
    """
    cdb, _, collection_mock = _make_mock_chromadb()
    collection_mock.query.return_value = {
        "ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]],
    }
    with patch("storage.chroma_store.chromadb", cdb):
        store = ChromaStore(path=tmp_path)
        store.query(embedding=[0.1, 0.2, 0.3], n_results=5)
    _, kwargs = collection_mock.query.call_args
    assert kwargs["query_embeddings"] == [[0.1, 0.2, 0.3]]


# ===================================================================== #
# Singleton
# ===================================================================== #
def test_get_chroma_store_returns_cached_singleton(tmp_path, monkeypatch):
    """HNSW index load is non-trivial. Two calls to get_chroma_store()
    must return the same instance. If lru_cache breaks, every loader run
    re-opens the persistent client.
    """
    cdb, _, _ = _make_mock_chromadb()
    monkeypatch.setattr(settings, "CHROMA_PATH", tmp_path / "singleton_chroma")
    with patch("storage.chroma_store.chromadb", cdb):
        a = get_chroma_store()
        b = get_chroma_store()
    assert a is b
    # PersistentClient called once across both get_chroma_store() calls
    assert cdb.PersistentClient.call_count == 1
