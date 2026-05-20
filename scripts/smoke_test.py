#!/usr/bin/env python3
"""4h smoke test — load N rows of a source end-to-end and verify both stores.

Requires: `poetry install` (full deps including torch, sentence-transformers,
datasets, chromadb, bm25s). First run downloads bge-m3 model (~2GB). Subsequent
runs are fast due to HF Hub cache + sentence-transformers cache.

Usage:
    python scripts/smoke_test.py --source hf_docs --limit 5

Steps (per the locked plan):
    1. Ingest `--limit` docs from `--source` with REAL deps (no mocks).
    2. Sample 3 chunk IDs from ChromaDB after ingestion.
    3. Verify each sampled id is present in BOTH stores.
    4. Verify §4.12 consistency:
           chroma.count() ≈ sum(state_db.chunk_count) ≈ bm25.count()
       within ±1% tolerance (or ±1 chunk at small N).
    5. Print a stats block (one line per metric) for grep/log scraping.

Exit codes:
    0  smoke test passed (everything wired correctly end-to-end)
    1  any assertion failed (diagnostic printed to stderr first)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make project root importable when run as `python scripts/smoke_test.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# NOTE: imports of project modules that transitively pull torch /
# sentence-transformers / chromadb / bm25s are deferred to `smoke_hf_docs`
# so `python scripts/smoke_test.py --help` works without `poetry install`.

_SAMPLE_SIZE = 3
# §4.12 tolerance: 1% of the max count, but never below 1 (small N case)
_CONSISTENCY_TOLERANCE_PCT = 0.01


def _fail(msg: str) -> int:
    """Print a failure diagnostic and return exit code 1."""
    print(f"FAIL: {msg}", file=sys.stderr)
    return 1


def _within_tolerance(a: int, b: int, max_count: int) -> bool:
    """§4.12: counts must agree within 1% of the largest, or exactly at small N."""
    tolerance = max(1, int(max_count * _CONSISTENCY_TOLERANCE_PCT))
    return abs(a - b) <= tolerance


def smoke_hf_docs(limit: int) -> int:
    """Run the hf_docs smoke test. Returns 0 on pass, 1 on failure."""
    # Phase 4.4: the §4.8 VESSL backend is wired in 4.5c. Until then, force
    # the contextual-retrieval flag OFF before config loads so loaders run
    # in pass-through mode. The production default (True) stays correct for
    # 4.5d onward; this override is removed when smoke_test grows backend
    # awareness (or a --enable-context CLI flag).
    import os
    os.environ["CONTEXTUAL_RETRIEVAL_ENABLED"] = "false"

    # Heavy imports deferred so `--help` works without `poetry install`.
    from config import settings
    from ingestion.loaders.hf_docs import load_hf_docs
    from storage import state_db
    from storage.bm25_store import get_bm25_store
    from storage.chroma_store import get_chroma_store

    print(f"=== Smoke test: source=hf_docs, limit={limit} ===\n")
    settings.ensure_data_dirs()
    state_db.init_db()

    started = time.time()
    chroma = get_chroma_store()
    bm25 = get_bm25_store()

    with state_db.get_conn() as conn:
        try:
            stats = load_hf_docs(
                conn=conn,
                chroma=chroma,
                bm25=bm25,
                limit=limit,
            )
        except Exception as e:  # noqa: BLE001
            return _fail(f"load_hf_docs raised {type(e).__name__}: {e}")

        # --- Sample 3 chunk IDs from ChromaDB ---
        # Accessing _collection directly is acceptable for a one-off CLI
        # script. If 4n/4o need this, extract `sample_ids()` on the store.
        sample = chroma._collection.get(limit=_SAMPLE_SIZE)  # type: ignore[attr-defined]
        sample_ids = sample.get("ids", [])
        if not sample_ids:
            return _fail("no chunks in ChromaDB after ingestion")

        # --- Verify each sampled id is in BOTH stores ---
        for cid in sample_ids:
            if cid not in bm25._id_index:  # noqa: SLF001
                return _fail(
                    f"chunk_id {cid!r} present in ChromaDB but NOT in bm25 — "
                    f"stores have drifted; §4.12 consistency violated"
                )

        # --- §4.12 consistency check ---
        chroma_n = chroma.count()
        bm25_n = bm25.count()
        sql_n = conn.execute(
            "SELECT COALESCE(SUM(chunk_count), 0) FROM ingested_documents "
            "WHERE source_type='docs'"
        ).fetchone()[0]
        max_n = max(chroma_n, bm25_n, sql_n)
        if max_n == 0:
            return _fail("all stores empty after ingestion — pipeline produced nothing")

        elapsed = time.time() - started

        # --- Stats block (one metric per line for grep/log scraping) ---
        print(f"source:             hf_docs")
        print(f"docs_processed:     {stats['docs_seen']}")
        print(f"docs_ingested:      {stats['docs_ingested']}")
        print(f"docs_skipped:       {stats['docs_skipped']}")
        print(f"docs_cleaned:       {stats['docs_cleaned']}")
        print(f"chunks_written:     {stats['chunks_added']}")
        print(f"dedup_skipped:      {stats['chunks_dropped_l2_dedup']}")
        print(f"chroma_count:       {chroma_n}")
        print(f"bm25_count:         {bm25_n}")
        print(f"state_db_count:     {sql_n}")
        print(f"sample_chunk_ids:   {sample_ids}")
        print(f"elapsed_seconds:    {elapsed:.2f}")
        print()

        # --- Pairwise consistency assertions (§4.12) ---
        pairs = [
            ("chroma vs state_db", chroma_n, sql_n),
            ("bm25 vs state_db",   bm25_n, sql_n),
            ("chroma vs bm25",     chroma_n, bm25_n),
        ]
        for label, a, b in pairs:
            if not _within_tolerance(a, b, max_n):
                tol = max(1, int(max_n * _CONSISTENCY_TOLERANCE_PCT))
                return _fail(
                    f"§4.12 consistency: {label} differ by {abs(a - b)} "
                    f"(tolerance {tol} = 1% of max count {max_n})"
                )

    print("OK — smoke test passed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="smoke_test.py",
        description=(
            "Smoke test for hf-rag-system loaders. Loads a small batch from the "
            "specified source end-to-end (real deps, real model, real stores) "
            "and verifies §4.12 cross-store consistency. Run from project root."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source",
        choices=["hf_docs"],  # only hf_docs is implemented in Phase 4.4
        default="hf_docs",
        help="Source to smoke-test (only hf_docs is wired in Phase 4.4; "
             "others land in 4i–4l).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Max documents to ingest. Keeps runtime + memory bounded; "
             "5 is enough to exercise every code path (default: 5).",
    )
    args = parser.parse_args()

    if args.source == "hf_docs":
        return smoke_hf_docs(args.limit)
    parser.error(f"unsupported source: {args.source}")
    return 1  # unreachable; parser.error exits


if __name__ == "__main__":
    sys.exit(main())
