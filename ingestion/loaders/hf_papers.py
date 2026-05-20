"""§4.4 — HF Papers loader (Source 3 of 5).

Phase 1 ingests abstracts only from huggingface.co/papers.
Full PDF ingestion is deferred to Phase 1.5 / Phase 2.

Source: huggingface.co/papers — daily-curated arXiv paper feed.

Pipeline per §4.4:
  1. Scrape huggingface.co/papers (or consume injected list).
  2. For each paper: extract arXiv ID, title, authors, abstract,
     publication_date, categories, and URLs.
  3. L1 dedup by arXiv ID against state_db.
  4. Each abstract is a SINGLE chunk (200-400 words; no splitting needed).
  5. Contextual enrichment (stub while flag is off — §4.8).
  6. Embed via bge-m3.
  7. Write to ChromaDB + bm25s + state_db.

Test injection: pass `papers` as an iterable of dicts:
  {"arxiv_id": str, "title": str|None, "abstract": str,
   "authors": list[str]|None, "publication_date": str|None,
   "categories": list[str]|None, "hf_paper_url": str|None,
   "arxiv_url": str|None}
`arxiv_id` and `abstract` are required; everything else is optional.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from typing import Any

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

_SOURCE_TYPE = "paper"
_HF_PAPERS_URL = "https://huggingface.co/papers"
_USER_AGENT = "hf-knowledge-hub-ingester/0.2 (research project)"


# --------------------------------------------------------------------- #
# Live scraping helpers (network path only)
# --------------------------------------------------------------------- #

def _scrape_hf_papers(limit: int | None = None) -> list[dict[str, Any]]:
    """Scrape huggingface.co/papers and return abstract-level dicts.

    The page lists recent papers. Each card has title, arXiv link,
    author list, and a summary/abstract. We extract these with
    BeautifulSoup. Rate limiting: the page is fetched once (it lists
    ~50-100 papers per page, enough for a smoke test).
    """
    import urllib.request  # noqa: PLC0415
    from bs4 import BeautifulSoup  # noqa: PLC0415

    req = urllib.request.Request(
        _HF_PAPERS_URL, headers={"User-Agent": _USER_AGENT}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="replace")

    soup = BeautifulSoup(html, "html.parser")
    papers: list[dict[str, Any]] = []

    for article in soup.find_all("article"):
        if limit is not None and len(papers) >= limit:
            break

        # arXiv link: href="/papers/2310.01848" or full arxiv URL
        link = article.find("a", href=True)
        if link is None:
            continue
        href = link["href"]
        arxiv_id = None
        if "/papers/" in href:
            arxiv_id = href.split("/papers/")[-1].split("?")[0].strip()
        elif "arxiv.org/abs/" in href:
            arxiv_id = href.split("/abs/")[-1].split("v")[0].strip()
        if not arxiv_id:
            continue

        title_el = article.find(["h3", "h2", "h1"])
        title = title_el.get_text(strip=True) if title_el else None

        abstract_el = article.find("p")
        abstract = abstract_el.get_text(strip=True) if abstract_el else ""
        if not abstract:
            continue

        papers.append({
            "arxiv_id": arxiv_id,
            "title": title,
            "abstract": abstract,
            "authors": None,
            "publication_date": None,
            "categories": None,
            "hf_paper_url": f"https://huggingface.co/papers/{arxiv_id}",
            "arxiv_url": f"https://arxiv.org/abs/{arxiv_id}",
        })

    return papers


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

def load_hf_papers(
    *,
    conn: sqlite3.Connection,
    embedder: Embedder | None = None,
    chroma: ChromaStore | None = None,
    bm25: BM25Store | None = None,
    papers: Iterable[dict[str, Any]] | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Run the hf_papers ingestion pipeline. Returns a stats dict.

    Args:
        conn:      SQLite connection for state + cache.
        embedder:  Optional override; else `get_embedder()`.
        chroma:    Optional override; else `get_chroma_store()`.
        bm25:      Optional override; else `get_bm25_store()`.
        papers:    Iterable of paper dicts. If None, scrapes
                   huggingface.co/papers (requires network).
                   Each dict: {arxiv_id, abstract, title, authors,
                               publication_date, categories,
                               hf_paper_url, arxiv_url}.
        limit:     Optional cap on papers processed.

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

    if papers is None:
        papers = _scrape_hf_papers(limit=limit)
        effective_limit: int | None = None  # already capped
    else:
        effective_limit = limit

    stats = _new_stats()

    for i, paper in enumerate(papers):
        if effective_limit is not None and i >= effective_limit:
            break
        stats["docs_seen"] += 1

        arxiv_id = (paper.get("arxiv_id") or "").strip()
        abstract = (paper.get("abstract") or "").strip()
        if not arxiv_id or not abstract:
            stats["docs_skipped"] += 1
            continue

        # source_key = arXiv ID — the canonical unique key per §4.4.
        source_key = arxiv_id

        # --- L1 dedup ---
        h = doc_hash(abstract)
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

        # --- Abstracts are single-chunk documents (§4.4) ---
        # No splitting: abstracts are 200-400 words and embed as one unit.
        chunk_text = abstract
        chunk_total = 1
        chunk_index = 0

        ch = chunk_hash(chunk_text)
        cid = compute_chunk_id(source_key, chunk_index)

        # --- L2 dedup (single-chunk docs: deduper used for simhash record) ---
        deduper = ChunkDeduper()
        if not deduper.check(ch, cid):
            # Extremely unlikely for an abstract but handle it gracefully.
            upsert_ingested_document(
                conn, source_type=_SOURCE_TYPE, source_key=source_key,
                content_hash=h, chunk_count=0,
            )
            stats["docs_ingested"] += 1
            stats["chunks_dropped_l2_dedup"] += 1
            continue

        # --- Enrich + embed + metadata ---
        text_to_embed, was_enriched = enrich(chunk_text, abstract, conn=conn)
        embedding = embedder.embed(text_to_embed)
        sim = compute_simhash(chunk_text)

        meta = ChunkMetadata(
            source_type=_SOURCE_TYPE,
            source_key=source_key,
            chunk_index=chunk_index,
            chunk_total=chunk_total,
            content_hash=ch,
            language="en",
            title=paper.get("title") or None,
            authors=paper.get("authors") or None,
            publication_date=paper.get("publication_date") or None,
            arxiv_id=arxiv_id,
            categories=paper.get("categories") or None,
            url=paper.get("hf_paper_url") or paper.get("arxiv_url") or None,
            has_situating_context=was_enriched,
            simhash=sim,
            also_appears_in=deduper.get_also_appears(cid),
        )

        # --- Write ---
        chroma.add_chunks(
            ids=[meta.chunk_id],
            documents=[chunk_text],
            embeddings=[embedding],
            metadatas=[meta.model_dump()],
        )
        bm25.add_chunks(
            ids=[meta.chunk_id],
            documents=[chunk_text],
            metadatas=[meta.model_dump()],
        )
        upsert_ingested_document(
            conn, source_type=_SOURCE_TYPE, source_key=source_key,
            content_hash=h, chunk_count=1,
        )
        stats["chunks_added"] += 1
        stats["docs_ingested"] += 1

    return stats
