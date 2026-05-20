"""Tests for scripts/vlm_bench.py — pure-Python utilities only.

All tests mock ChromaDB and skip the VLM/GPU path so the suite runs
in the local dev venv without transformers, torch, or pillow installed.
"""
from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest

from scripts.vlm_bench import _load_image_urls, _print_summary


# --------------------------------------------------------------------- #
# Helpers — fake ChromaStore
# --------------------------------------------------------------------- #

def _make_chroma(metadatas: list[dict[str, Any]]) -> MagicMock:
    """Return a MagicMock whose _collection.get() returns `metadatas`."""
    mock = MagicMock()
    mock._collection.get.return_value = {"metadatas": metadatas}
    return mock


# --------------------------------------------------------------------- #
# _load_image_urls
# --------------------------------------------------------------------- #

def test_load_image_urls_returns_urls_from_blog_chunks():
    chroma = _make_chroma([
        {"source_type": "blog", "referenced_images": json.dumps(["https://example.com/a.png"])},
    ])
    urls = _load_image_urls(chroma, limit=10)
    assert urls == ["https://example.com/a.png"]


def test_load_image_urls_deduplicates_across_chunks():
    url = "https://example.com/img.png"
    chroma = _make_chroma([
        {"source_type": "blog", "referenced_images": json.dumps([url])},
        {"source_type": "blog", "referenced_images": json.dumps([url])},
    ])
    urls = _load_image_urls(chroma, limit=10)
    assert urls == [url]


def test_load_image_urls_skips_empty_lists():
    chroma = _make_chroma([
        {"source_type": "blog", "referenced_images": "[]"},
        {"source_type": "blog", "referenced_images": json.dumps(["https://ok.com/img.png"])},
    ])
    urls = _load_image_urls(chroma, limit=10)
    assert len(urls) == 1
    assert "https://ok.com/img.png" in urls


def test_load_image_urls_skips_missing_key():
    chroma = _make_chroma([
        {"source_type": "blog"},  # no referenced_images key
        {"source_type": "blog", "referenced_images": json.dumps(["https://a.com/b.jpg"])},
    ])
    urls = _load_image_urls(chroma, limit=10)
    assert urls == ["https://a.com/b.jpg"]


def test_load_image_urls_respects_limit():
    metadatas = [
        {"source_type": "blog", "referenced_images": json.dumps([f"https://x.com/{i}.png"])}
        for i in range(20)
    ]
    chroma = _make_chroma(metadatas)
    urls = _load_image_urls(chroma, limit=5)
    assert len(urls) == 5


def test_load_image_urls_returns_empty_list_when_no_images():
    chroma = _make_chroma([
        {"source_type": "blog", "referenced_images": "[]"},
    ])
    urls = _load_image_urls(chroma, limit=10)
    assert urls == []


def test_load_image_urls_returns_empty_on_empty_collection():
    chroma = _make_chroma([])
    urls = _load_image_urls(chroma, limit=10)
    assert urls == []


def test_load_image_urls_handles_chroma_exception(capsys):
    """Falls back to unfiltered get() when where-filter raises."""
    mock = MagicMock()
    # First call (with where=) raises; second call (without) returns data.
    mock._collection.get.side_effect = [
        Exception("where not supported"),
        {"metadatas": [{"source_type": "blog", "referenced_images": json.dumps(["https://fallback.com/img.png"])}]},
    ]
    urls = _load_image_urls(mock, limit=10)
    assert urls == ["https://fallback.com/img.png"]


def test_load_image_urls_handles_invalid_json_gracefully():
    chroma = _make_chroma([
        {"source_type": "blog", "referenced_images": "not-json"},
        {"source_type": "blog", "referenced_images": json.dumps(["https://valid.com/img.png"])},
    ])
    urls = _load_image_urls(chroma, limit=10)
    assert urls == ["https://valid.com/img.png"]


# --------------------------------------------------------------------- #
# _print_summary
# --------------------------------------------------------------------- #

def test_print_summary_shows_zero_cost(capsys):
    results = [
        {"url": "https://a.com/img.png", "caption": "A dog.", "latency_s": 1.2},
        {"url": "https://b.com/img.png", "caption": None, "error": "download_failed", "latency_s": None},
    ]
    _print_summary(results)
    out = capsys.readouterr().out
    assert "$0.00" in out
    assert "OSS model" in out


def test_print_summary_counts_errors(capsys):
    results = [
        {"url": "u1", "caption": "ok", "latency_s": 0.5},
        {"url": "u2", "caption": None, "error": "download_failed", "latency_s": None},
        {"url": "u3", "caption": None, "error": "inference_failed", "latency_s": 2.0},
    ]
    _print_summary(results)
    out = capsys.readouterr().out
    assert "captions_ok:       1" in out
    assert "errors:            2" in out


def test_print_summary_avg_latency_excludes_none(capsys):
    results = [
        {"url": "u1", "caption": "ok", "latency_s": 2.0},
        {"url": "u2", "caption": "ok", "latency_s": 4.0},
        {"url": "u3", "caption": None, "latency_s": None},
    ]
    _print_summary(results)
    out = capsys.readouterr().out
    # avg of [2.0, 4.0] = 3.00
    assert "3.00" in out


def test_print_summary_no_latencies(capsys):
    """Summary doesn't crash when all results are download failures."""
    results = [
        {"url": "u1", "caption": None, "error": "download_failed", "latency_s": None},
    ]
    _print_summary(results)  # must not raise
    out = capsys.readouterr().out
    assert "$0.00" in out
