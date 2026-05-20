"""§4.5 — HF Cookbook loader (Source 4 of 5).

Source: github.com/huggingface/cookbook — Jupyter notebooks under
        notebooks/en/*.ipynb

Pipeline per §4.5:
  1. Clone/pull the cookbook repo (or consume injected notebook list).
  2. For each .ipynb: parse with nbformat, flatten cells into a single
     document where each cell is a section with a [CELL_TYPE: ...] marker.
     Code cells are wrapped in fenced code blocks (language from
     kernelspec metadata or 'python' default).
  3. L1 dedup by notebook_path (file path within the repo).
  4. Notebook-aware chunker: pack cells into chunks at target size 1200,
     never splitting mid-cell, minimum effective chunk size 400.
  5. L2 intra-doc chunk-content dedup.
  6. Contextual enrichment (stub while flag is off — §4.8).
  7. Embed via bge-m3.
  8. Write to ChromaDB + bm25s + state_db.

Test injection: pass `notebooks` as an iterable of dicts:
  {"notebook_path": str,
   "cells": [{"cell_type": "markdown"|"code"|"raw",
               "source": str,
               "language": str|None}],
   "title": str|None, "authors": list[str]|None, "tags": list[str]|None}

`notebook_path` and `cells` are required; everything else is optional.
"""
from __future__ import annotations

import sqlite3
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ingestion.chunking.splitter import split_markdown
from ingestion.context import enrich
from ingestion.dedup import (
    ChunkDeduper,
    chunk_hash,
    cleanup_stale_chunks,
    compute_simhash,
    doc_hash,
    doc_needs_ingestion,
)
from ingestion.embedder import Embedder, get_embedder
from ingestion.metadata_schema import ChunkMetadata, compute_chunk_id
from storage.bm25_store import BM25Store, get_bm25_store
from storage.chroma_store import ChromaStore, get_chroma_store
from storage.state_db import upsert_ingested_document

_SOURCE_TYPE = "cookbook"
_COOKBOOK_REPO_URL = "https://github.com/huggingface/cookbook.git"
_NOTEBOOK_GLOB = "notebooks/en/**/*.ipynb"

# Notebook-aware chunker params per §4.5
_CHUNK_TARGET = 1200
_CHUNK_MINIMUM = 400


# --------------------------------------------------------------------- #
# Notebook parsing
# --------------------------------------------------------------------- #

def _cell_to_text(cell: dict[str, Any]) -> str:
    """Convert one notebook cell dict to its text representation.

    Output: a `[CELL_TYPE: <type>]` header followed by the cell content.
    Code cells are wrapped in fenced blocks (language from cell or kernel).
    """
    cell_type = cell.get("cell_type", "raw")
    source = cell.get("source", "")
    if isinstance(source, list):
        source = "".join(source)
    source = source.strip()
    if not source:
        return ""

    if cell_type == "code":
        lang = cell.get("language", "python")
        return f"[CELL_TYPE: code]\n\n```{lang}\n{source}\n```"
    elif cell_type == "markdown":
        return f"[CELL_TYPE: markdown]\n\n{source}"
    else:
        # raw / output — include as plain text
        return f"[CELL_TYPE: {cell_type}]\n\n{source}"


def _flatten_notebook(cells: list[dict[str, Any]], title: str | None) -> str:
    """Flatten all cells into a single markdown document.

    Prepend the notebook title (if any) as an H1 so every chunk carries it.
    """
    parts: list[str] = []
    if title:
        parts.append(f"# {title}")

    for cell in cells:
        text = _cell_to_text(cell)
        if text:
            parts.append(text)

    return "\n\n".join(parts)


def _notebook_aware_split(text: str, title: str | None) -> list[str]:
    """Split a flattened notebook into chunks that respect cell boundaries.

    Strategy:
      1. Split on `[CELL_TYPE: ...]` markers to get one block per cell.
      2. Greedily pack blocks into chunks until target size is reached.
      3. If a single block exceeds target, recursively split with the
         markdown splitter (code blocks remain atomic per §4.10).
      4. Each chunk is prepended with the notebook title (if any) for
         structural context.

    Chunks below the minimum are merged into the preceding chunk to avoid
    useless sub-minimum fragments.
    """
    if not text.strip():
        return []

    title_prefix = f"# {title}\n\n" if title else ""

    # Split into blocks at [CELL_TYPE: ...] markers while preserving them.
    import re  # noqa: PLC0415
    raw_blocks = re.split(r"(?=\[CELL_TYPE: )", text)
    blocks = [b.strip() for b in raw_blocks if b.strip()]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for block in blocks:
        blen = len(block)

        if blen > _CHUNK_TARGET:
            # Block too large — split it with the markdown splitter.
            if current:
                chunks.append(title_prefix + "\n\n".join(current))
                current, current_len = [], 0
            sub_chunks = split_markdown(block, chunk_size=_CHUNK_TARGET, chunk_overlap=0)
            for sc in sub_chunks:
                chunks.append(title_prefix + sc)
            continue

        if current_len + blen > _CHUNK_TARGET and current:
            chunks.append(title_prefix + "\n\n".join(current))
            current, current_len = [], 0

        current.append(block)
        current_len += blen

    if current:
        chunk_text = title_prefix + "\n\n".join(current)
        # Merge trailing sub-minimum chunk into the previous if possible.
        if len(chunk_text) < _CHUNK_MINIMUM and chunks:
            chunks[-1] = chunks[-1] + "\n\n" + "\n\n".join(current)
        else:
            chunks.append(chunk_text)

    return chunks


# --------------------------------------------------------------------- #
# Live loading helpers (network path only)
# --------------------------------------------------------------------- #

def _clone_or_pull(local_path: Path) -> None:
    """Clone the cookbook repo, or pull if it already exists."""
    if local_path.exists():
        subprocess.run(
            ["git", "-C", str(local_path), "pull", "--quiet"],
            check=True,
        )
    else:
        subprocess.run(
            ["git", "clone", "--quiet", _COOKBOOK_REPO_URL, str(local_path)],
            check=True,
        )


def _load_notebooks_from_disk(repo_path: Path) -> Iterable[dict[str, Any]]:
    """Yield notebook dicts from all .ipynb files under notebooks/en/."""
    import nbformat  # noqa: PLC0415

    for nb_file in sorted(repo_path.glob(_NOTEBOOK_GLOB)):
        try:
            nb = nbformat.read(nb_file, as_version=4)
        except Exception:  # noqa: BLE001
            continue

        # Extract language from kernelspec or language_info
        meta = nb.get("metadata", {})
        kernel_lang = (
            meta.get("kernelspec", {}).get("language", "")
            or meta.get("language_info", {}).get("name", "")
            or "python"
        )

        # Notebook title: first markdown cell that starts with `# `
        title: str | None = None
        for cell in nb.cells:
            if cell.cell_type == "markdown":
                src = "".join(cell.source).strip()
                if src.startswith("# "):
                    title = src.split("\n")[0][2:].strip()
                    break

        cells = [
            {
                "cell_type": cell.cell_type,
                "source": "".join(cell.source),
                "language": kernel_lang if cell.cell_type == "code" else None,
            }
            for cell in nb.cells
        ]

        relative_path = nb_file.relative_to(repo_path)
        yield {
            "notebook_path": str(relative_path),
            "cells": cells,
            "title": title,
            "authors": None,
            "tags": None,
        }


# --------------------------------------------------------------------- #
# Stats
# --------------------------------------------------------------------- #

def _new_stats() -> dict[str, int]:
    return {
        "docs_seen": 0,
        "docs_skipped": 0,
        "docs_cleaned": 0,
        "docs_ingested": 0,
        "chunks_added": 0,
        "chunks_dropped_l2_dedup": 0,
    }


# --------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------- #

def load_hf_cookbook(
    *,
    conn: sqlite3.Connection,
    embedder: Embedder | None = None,
    chroma: ChromaStore | None = None,
    bm25: BM25Store | None = None,
    notebooks: Iterable[dict[str, Any]] | None = None,
    repo_path: Path | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Run the hf_cookbook ingestion pipeline. Returns a stats dict.

    Args:
        conn:          SQLite connection for state + cache.
        embedder:      Optional override; else `get_embedder()`.
        chroma:        Optional override; else `get_chroma_store()`.
        bm25:          Optional override; else `get_bm25_store()`.
        notebooks:     Iterable of notebook dicts. If None, clones/pulls
                       the cookbook repo (requires git + network).
        repo_path:     Where to clone the repo. Defaults to data/cookbook.
                       Ignored when `notebooks` is provided.
        limit:         Optional cap on notebooks processed.

    Returns:
        {docs_seen, docs_skipped, docs_cleaned, docs_ingested,
         chunks_added, chunks_dropped_l2_dedup}
    """
    if embedder is None:
        embedder = get_embedder()
    if chroma is None:
        chroma = get_chroma_store()
    if bm25 is None:
        bm25 = get_bm25_store()

    if notebooks is None:
        from config import settings  # noqa: PLC0415
        rp = repo_path or (settings.DATA_DIR / "cookbook")
        _clone_or_pull(rp)
        notebooks_iter: Iterable[dict[str, Any]] = _load_notebooks_from_disk(rp)
        effective_limit = limit
    else:
        notebooks_iter = notebooks
        effective_limit = limit

    stats = _new_stats()

    for i, nb in enumerate(notebooks_iter):
        if effective_limit is not None and i >= effective_limit:
            break
        stats["docs_seen"] += 1

        notebook_path = (nb.get("notebook_path") or "").strip()
        cells = nb.get("cells") or []
        if not notebook_path or not cells:
            stats["docs_skipped"] += 1
            continue

        source_key = notebook_path
        title = nb.get("title") or None

        # --- Flatten ---
        flat_text = _flatten_notebook(cells, title=title)
        if not flat_text.strip():
            stats["docs_skipped"] += 1
            continue

        # --- L1 dedup ---
        h = doc_hash(flat_text)
        needs, must_cleanup = doc_needs_ingestion(
            conn,
            source_type=_SOURCE_TYPE,
            source_key=source_key,
            content_hash=h,
        )
        if not needs:
            stats["docs_skipped"] += 1
            continue
        if must_cleanup:
            cleanup_stale_chunks(
                chroma, bm25,
                source_type=_SOURCE_TYPE, source_key=source_key,
            )
            stats["docs_cleaned"] += 1

        # --- Notebook-aware split ---
        chunks = _notebook_aware_split(flat_text, title=title)
        if not chunks:
            stats["docs_skipped"] += 1
            continue
        chunk_total = len(chunks)

        # --- L2 dedup ---
        deduper = ChunkDeduper()
        kept: list[tuple[str, int, str, str]] = []
        for idx, chunk_text in enumerate(chunks):
            ch = chunk_hash(chunk_text)
            cid = compute_chunk_id(source_key, idx)
            if deduper.check(ch, cid):
                kept.append((chunk_text, idx, ch, cid))
            else:
                stats["chunks_dropped_l2_dedup"] += 1

        if not kept:
            upsert_ingested_document(
                conn, source_type=_SOURCE_TYPE, source_key=source_key,
                content_hash=h, chunk_count=0,
            )
            stats["docs_ingested"] += 1
            continue

        # --- Enrich + embed + metadata ---
        authors = nb.get("authors") or None
        tags = nb.get("tags") or None

        ids: list[str] = []
        documents: list[str] = []
        embeddings: list[list[float]] = []
        metadatas: list[dict[str, Any]] = []

        for chunk_text, idx, ch, cid in kept:
            text_to_embed, was_enriched = enrich(chunk_text, flat_text, conn=conn)
            embedding = embedder.embed(text_to_embed)
            sim = compute_simhash(chunk_text)

            meta = ChunkMetadata(
                source_type=_SOURCE_TYPE,
                source_key=source_key,
                chunk_index=idx,
                chunk_total=chunk_total,
                content_hash=ch,
                language="en",
                notebook_path=notebook_path,
                title=title,
                authors=authors,
                tags=tags,
                has_situating_context=was_enriched,
                simhash=sim,
                also_appears_in=deduper.get_also_appears(cid),
            )
            ids.append(meta.chunk_id)
            documents.append(chunk_text)
            embeddings.append(embedding)
            metadatas.append(meta.model_dump())

        # --- Write ---
        chroma.add_chunks(
            ids=ids, documents=documents,
            embeddings=embeddings, metadatas=metadatas,
        )
        bm25.add_chunks(ids=ids, documents=documents, metadatas=metadatas)
        upsert_ingested_document(
            conn, source_type=_SOURCE_TYPE, source_key=source_key,
            content_hash=h, chunk_count=len(ids),
        )
        stats["chunks_added"] += len(ids)
        stats["docs_ingested"] += 1

    return stats
