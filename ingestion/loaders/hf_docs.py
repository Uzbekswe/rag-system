"""§4.2 — HF Documentation Dataset loader (Source 1 of 5).

Source: `m-ric/huggingface_doc` on the HuggingFace Hub. Each row has:
  * `text`   — markdown body of one source file
  * `source` — path within the original repo, e.g.
                `huggingface/transformers/docs/source/en/model_doc/bert.md`

This is the first source ingested end-to-end and the integration test
for modules 4a–4f. The pipeline mirrors §4.2:

  1. L1 doc dedup (skip unchanged / cleanup-then-reingest on hash change)
  2. Parse source path → repo, doc_path, language
  3. Recursive markdown split (chunk_size=1024, overlap=128 per §4.2)
  4. L2 chunk-content dedup (drop in-doc dups; track also_appears_in)
  5. Contextual enrichment (stub no-op while flag is off — 4f)
  6. Embed contextualized text via bge-m3 (4b′)
  7. Compute simhash (cross-corpus comparison deferred to 4o)
  8. Write to ChromaDB + bm25s + `ingested_documents` (one transaction
     per document — failure of one doc doesn't lose the others)

All service deps (embedder, chroma_store, bm25_store, dataset) accept
`None` and fall back to their process-wide singletons, enabling tests
to inject mocks without monkey-patching globals.
"""
from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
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

_DATASET_NAME = "m-ric/huggingface_doc"
_SOURCE_TYPE = "docs"

# Source field pattern: huggingface/<repo>/docs/source/<lang>/<doc_path>.md
# `huggingface/` prefix is optional (some forks omit it).
_SOURCE_PATTERN = re.compile(
    r"^(?:huggingface/)?(?P<repo>[^/]+)/docs/source/(?P<lang>[^/]+)/(?P<doc_path>.+?)(?:\.md)?$"
)


def _parse_source_path(source: str) -> tuple[str, str, str]:
    """Extract (repo, doc_path, language) from the dataset's `source` field.

    Falls back to defensive defaults rather than raising — one weirdly
    structured row shouldn't crash a 5000-document ingestion. Defaults:
    repo = first path segment, doc_path = remainder (stripped of `.md`),
    language = 'en'.
    """
    m = _SOURCE_PATTERN.match(source)
    if m:
        return m.group("repo"), m.group("doc_path"), m.group("lang")
    parts = source.split("/")
    repo = parts[0] if parts else "unknown"
    doc_path = "/".join(parts[1:]) if len(parts) > 1 else source
    if doc_path.endswith(".md"):
        doc_path = doc_path[:-3]
    return repo, doc_path, "en"


def _new_stats() -> dict[str, int]:
    return {
        "docs_seen": 0,
        "docs_skipped": 0,
        "docs_cleaned": 0,
        "docs_ingested": 0,
        "chunks_added": 0,
        "chunks_dropped_l2_dedup": 0,
    }


def load_hf_docs(
    *,
    conn: sqlite3.Connection,
    embedder: Embedder | None = None,
    chroma: ChromaStore | None = None,
    bm25: BM25Store | None = None,
    dataset: Iterable[dict[str, Any]] | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Run the hf_docs ingestion pipeline. Returns a stats dict.

    Args:
        conn:      SQLite connection for state + cache.
        embedder:  Optional override; else `get_embedder()`.
        chroma:    Optional override; else `get_chroma_store()`.
        bm25:      Optional override; else `get_bm25_store()`.
        dataset:   Iterable of `{text, source}` dicts. If None, lazy-loads
                   `m-ric/huggingface_doc` from the Hub (requires `datasets`
                   installed; tests inject a list and skip this path).
        limit:     Optional cap on rows processed (smoke tests).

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
    if dataset is None:
        # Lazy import — keeps `datasets` out of the test venv when injected.
        from datasets import load_dataset  # noqa: PLC0415
        dataset = load_dataset(_DATASET_NAME, split="train")

    stats = _new_stats()

    for i, row in enumerate(dataset):
        if limit is not None and i >= limit:
            break
        stats["docs_seen"] += 1

        text = (row.get("text") or "").strip()
        source_key = row.get("source") or ""
        if not text or not source_key:
            stats["docs_skipped"] += 1
            continue

        # ---------- L1 dedup ----------
        h = doc_hash(text)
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

        # ---------- parse + split ----------
        repo, doc_path, language = _parse_source_path(source_key)
        chunks = split_markdown(text, chunk_size=1024, chunk_overlap=128)
        if not chunks:
            stats["docs_skipped"] += 1
            continue
        chunk_total = len(chunks)

        # ---------- L2 dedup pass ----------
        deduper = ChunkDeduper()
        kept: list[tuple[str, int, str, str]] = []  # (text, idx, hash, chunk_id)
        for idx, chunk_text in enumerate(chunks):
            ch = chunk_hash(chunk_text)
            cid = compute_chunk_id(source_key, idx)
            if deduper.check(ch, cid):
                kept.append((chunk_text, idx, ch, cid))
            else:
                stats["chunks_dropped_l2_dedup"] += 1

        if not kept:
            # Edge: every chunk was a dup of an earlier one in the same doc.
            # Still record so L1 hash matches on the next run (avoids re-doing).
            upsert_ingested_document(
                conn,
                source_type=_SOURCE_TYPE, source_key=source_key,
                content_hash=h, chunk_count=0,
            )
            stats["docs_ingested"] += 1
            continue

        # ---------- enrich + embed + finalize metadata ----------
        ids: list[str] = []
        documents: list[str] = []
        embeddings: list[list[float]] = []
        metadatas: list[dict[str, Any]] = []
        for chunk_text, idx, ch, cid in kept:
            text_to_embed, was_enriched = enrich(chunk_text, text, conn=conn)
            embedding = embedder.embed(text_to_embed)
            sim = compute_simhash(chunk_text)

            meta = ChunkMetadata(
                source_type=_SOURCE_TYPE,
                source_key=source_key,
                chunk_index=idx,
                chunk_total=chunk_total,
                content_hash=ch,
                language=language,
                repo=repo,
                doc_path=doc_path,
                has_situating_context=was_enriched,
                simhash=sim,
                also_appears_in=deduper.get_also_appears(cid),
            )
            ids.append(meta.chunk_id)
            documents.append(chunk_text)
            embeddings.append(embedding)
            metadatas.append(meta.model_dump())

        # ---------- write ----------
        chroma.add_chunks(
            ids=ids, documents=documents,
            embeddings=embeddings, metadatas=metadatas,
        )
        bm25.add_chunks(ids=ids, documents=documents, metadatas=metadatas)
        upsert_ingested_document(
            conn,
            source_type=_SOURCE_TYPE, source_key=source_key,
            content_hash=h, chunk_count=len(ids),
        )
        stats["chunks_added"] += len(ids)
        stats["docs_ingested"] += 1

    return stats
