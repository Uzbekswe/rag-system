"""Tests for ingestion.embedder — bge-m3 wrapper contract.

The actual `sentence_transformers` package is NOT a hard dependency for
these tests — we install a `MagicMock` into `sys.modules` *before*
importing `ingestion.embedder`. This keeps tests fast (ms) and CI-light
(no torch, no model download).

Each test pins one behavior with a Rule-9 docstring explaining what
breaks downstream if the behavior drifts.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

# CRITICAL: must run BEFORE `from ingestion.embedder import ...`. Without
# this, the embedder module's top-level `from sentence_transformers import
# SentenceTransformer` would fail with ImportError in the test venv.
sys.modules["sentence_transformers"] = MagicMock()

import pytest  # noqa: E402

from config import settings  # noqa: E402
from ingestion.embedder import Embedder, get_embedder  # noqa: E402


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #
def _make_mock_st_class(dim: int = 1024):
    """Build a (class_mock, instance_mock) pair for SentenceTransformer.

    The class mock returns the instance mock when called. The instance
    mock supports `.get_sentence_embedding_dimension()` and `.encode(...)`.
    `.encode` returns a list of nested lists shaped (N, dim) where each
    row supports `.tolist()` (mimicking a numpy 1-D array).
    """
    class _FakeVector(list):
        """list subclass with .tolist() so we don't need numpy in tests."""
        def tolist(self):
            return list(self)

    mock_class = MagicMock(name="SentenceTransformer")
    mock_instance = MagicMock(name="model_instance")
    mock_instance.get_sentence_embedding_dimension.return_value = dim

    def fake_encode(inputs, **kwargs):
        return [_FakeVector([0.1] * dim) for _ in inputs]

    mock_instance.encode.side_effect = fake_encode
    mock_class.return_value = mock_instance
    return mock_class, mock_instance


@pytest.fixture(autouse=True)
def _reset_singleton():
    """Clear the `get_embedder` lru_cache between tests so each test sees
    a fresh construction path. Otherwise the first test's mock would be
    cached for subsequent tests."""
    get_embedder.cache_clear()
    yield
    get_embedder.cache_clear()


# --------------------------------------------------------------------- #
# 1. Defaults from settings
# --------------------------------------------------------------------- #
def test_embedder_loads_with_settings_defaults():
    """No-arg construction must use `settings.EMBEDDING_MODEL` and
    `settings.EMBEDDING_DEVICE`. If we accidentally hardcode a model or
    device, the runtime device-detection logic (`_detect_device`) becomes
    decorative.
    """
    mock_class, _ = _make_mock_st_class()
    with patch("ingestion.embedder.SentenceTransformer", mock_class):
        e = Embedder()
    mock_class.assert_called_once_with(
        settings.EMBEDDING_MODEL, device=settings.EMBEDDING_DEVICE
    )
    assert e.model_name == settings.EMBEDDING_MODEL
    assert e.device == settings.EMBEDDING_DEVICE


# --------------------------------------------------------------------- #
# 2. Dimension mismatch fails loud (Rule 12)
# --------------------------------------------------------------------- #
def test_dimension_mismatch_fails_loud():
    """If the chosen model produces vectors of a different dim than
    `settings.EMBEDDING_DIM`, raise at construction. Silently writing
    wrong-dim vectors to Chroma would make every query return garbage,
    and the bug would surface only at retrieval — much harder to trace.
    """
    mock_class, _ = _make_mock_st_class(dim=512)  # wrong dim
    with patch("ingestion.embedder.SentenceTransformer", mock_class):
        with pytest.raises(RuntimeError, match="dim mismatch"):
            Embedder()


# --------------------------------------------------------------------- #
# 3. Single-string API
# --------------------------------------------------------------------- #
def test_embed_single_string_returns_flat_vector():
    """`embed("text") → list[float]` of length EMBEDDING_DIM. Loaders call
    this once per chunk with the contextualized text. A list-of-lists
    return here would break the chroma_store contract.
    """
    mock_class, _ = _make_mock_st_class()
    with patch("ingestion.embedder.SentenceTransformer", mock_class):
        e = Embedder()
        result = e.embed("a single chunk")
    assert isinstance(result, list)
    assert len(result) == settings.EMBEDDING_DIM
    assert all(isinstance(v, float) for v in result)


# --------------------------------------------------------------------- #
# 4. Batch API
# --------------------------------------------------------------------- #
def test_embed_batch_returns_list_of_vectors():
    """`embed([s1, s2, ...]) → list[list[float]]`. Loaders use this to
    batch many chunks per encode call — far more efficient than per-chunk
    calls because the model amortizes its forward pass.
    """
    mock_class, _ = _make_mock_st_class()
    with patch("ingestion.embedder.SentenceTransformer", mock_class):
        e = Embedder()
        result = e.embed(["a", "b", "c"])
    assert len(result) == 3
    assert all(len(v) == settings.EMBEDDING_DIM for v in result)
    assert all(isinstance(v, list) for v in result)


# --------------------------------------------------------------------- #
# 5. Edge cases: empty inputs
# --------------------------------------------------------------------- #
def test_embed_empty_list_returns_empty_list():
    """An empty batch returns `[]` — defensive convenience for loaders
    that may produce zero chunks from a degenerate document.
    """
    mock_class, _ = _make_mock_st_class()
    with patch("ingestion.embedder.SentenceTransformer", mock_class):
        e = Embedder()
        assert e.embed([]) == []


def test_embed_empty_string_raises_value_error():
    """An empty string would yield a model-dependent garbage vector that
    silently corrupts retrieval. Fail loud (Rule 12) so loader bugs
    producing empty chunks surface at ingestion, not at query.
    """
    mock_class, _ = _make_mock_st_class()
    with patch("ingestion.embedder.SentenceTransformer", mock_class):
        e = Embedder()
        with pytest.raises(ValueError, match="non-empty"):
            e.embed("")


def test_embed_list_with_empty_string_raises():
    """Same intent at batch level: one bad chunk fails the whole call so
    the loader knows it has a quality issue, not just bad downstream
    rankings.
    """
    mock_class, _ = _make_mock_st_class()
    with patch("ingestion.embedder.SentenceTransformer", mock_class):
        e = Embedder()
        with pytest.raises(ValueError, match="non-empty"):
            e.embed(["good", "", "also good"])


# --------------------------------------------------------------------- #
# 6. Normalization (cosine similarity contract)
# --------------------------------------------------------------------- #
def test_embed_normalize_embeddings_passed_to_encode_by_default():
    """bge-m3 vectors must be L2-normalized for ChromaDB's default cosine
    similarity to produce correct scores. If `normalize_embeddings` ever
    flips to False, retrieval ranking becomes magnitude-sensitive.
    """
    mock_class, mock_instance = _make_mock_st_class()
    with patch("ingestion.embedder.SentenceTransformer", mock_class):
        e = Embedder()
        e.embed("hello")
    _, kwargs = mock_instance.encode.call_args
    assert kwargs.get("normalize_embeddings") is True


# --------------------------------------------------------------------- #
# 7. Singleton caching
# --------------------------------------------------------------------- #
def test_get_embedder_returns_cached_singleton():
    """bge-m3 loads ~2GB into memory. A second call to `get_embedder()`
    must return the SAME instance, not reload the model. If lru_cache
    breaks, ingestion of 5 sources reloads bge-m3 five times.
    """
    mock_class, _ = _make_mock_st_class()
    with patch("ingestion.embedder.SentenceTransformer", mock_class):
        a = get_embedder()
        b = get_embedder()
    assert a is b
    # Constructor called only once across both get_embedder() calls
    assert mock_class.call_count == 1


# --------------------------------------------------------------------- #
# 8. Explicit device override
# --------------------------------------------------------------------- #
def test_explicit_device_override_wins_over_settings():
    """`Embedder(device='cpu')` must use 'cpu', not settings default.
    Useful for forcing CPU during debugging on a Mac (MPS sometimes
    misbehaves on edge-case models).
    """
    mock_class, _ = _make_mock_st_class()
    with patch("ingestion.embedder.SentenceTransformer", mock_class):
        e = Embedder(device="cpu")
    _, kwargs = mock_class.call_args
    assert kwargs.get("device") == "cpu"
    assert e.device == "cpu"


# --------------------------------------------------------------------- #
# 9. Python-native floats (ChromaDB + JSON serialization)
# --------------------------------------------------------------------- #
def test_returns_python_floats_not_numpy_scalars():
    """ChromaDB's HTTP wire format and our trace JSON both require Python
    floats; numpy scalars round-trip incorrectly. `.tolist()` must run
    on every vector to convert numpy scalars to Python floats.
    """
    mock_class, _ = _make_mock_st_class()
    with patch("ingestion.embedder.SentenceTransformer", mock_class):
        e = Embedder()
        result = e.embed("hello")
    for v in result:
        assert type(v) is float  # not numpy.float32 / numpy.float64


# --------------------------------------------------------------------- #
# 10. `.dim` accessor
# --------------------------------------------------------------------- #
def test_dim_property_reflects_model_output():
    """`embedder.dim` is used by chroma_store on collection creation to
    declare the embedding-function shape. Must match what `encode()`
    returns or Chroma rejects writes.
    """
    mock_class, _ = _make_mock_st_class()
    with patch("ingestion.embedder.SentenceTransformer", mock_class):
        e = Embedder()
    assert e.dim == settings.EMBEDDING_DIM
