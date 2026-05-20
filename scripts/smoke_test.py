#!/usr/bin/env python3
"""4n smoke test — load N rows of each source end-to-end and verify both stores.

Requires: `poetry install` (full deps including torch, sentence-transformers,
datasets, chromadb, bm25s). First run downloads bge-m3 model (~2GB). Subsequent
runs are fast due to HF Hub cache + sentence-transformers cache.

Usage:
    python scripts/smoke_test.py                          # default: hf_docs, limit=5
    python scripts/smoke_test.py --source hf_docs         # single source
    python scripts/smoke_test.py --source all --limit 3   # all 5 sources, 3 docs each

Steps (per the locked plan):
    1. Ingest `--limit` docs from `--source` with REAL deps (no mocks).
    2. Sample 2 chunk IDs from ChromaDB after ingestion (per source).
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
# sentence-transformers / chromadb / bm25s are deferred to each smoke_*
# function so `python scripts/smoke_test.py --help` works without
# `poetry install`.

_SAMPLE_SIZE = 2
# §4.12 tolerance: 1% of the max count, but never below 1 (small N case)
_CONSISTENCY_TOLERANCE_PCT = 0.01

_ALL_SOURCES = ["hf_docs", "hf_blog", "hf_papers", "hf_cookbook", "hf_api_ref"]

# source_type values written to ingested_documents by each loader
_SOURCE_TYPE = {
    "hf_docs":     "docs",
    "hf_blog":     "blog",
    "hf_papers":   "paper",
    "hf_cookbook": "cookbook",
    "hf_api_ref":  "api_ref",
}


def _fail(msg: str) -> int:
    """Print a failure diagnostic and return exit code 1."""
    print(f"FAIL: {msg}", file=sys.stderr)
    return 1


def _within_tolerance(a: int, b: int, max_count: int) -> bool:
    """§4.12: counts must agree within 1% of the largest, or exactly at small N."""
    tolerance = max(1, int(max_count * _CONSISTENCY_TOLERANCE_PCT))
    return abs(a - b) <= tolerance


def _setup_env() -> None:
    """Force contextual retrieval off before any config import.

    The VESSL backend is a separate batch job; smoke tests run locally
    without a GPU. This override is the documented stub mode (§4.5c).
    """
    import os  # noqa: PLC0415
    os.environ["CONTEXTUAL_RETRIEVAL_ENABLED"] = "false"


def _run_loader(source: str, conn, chroma, bm25, limit: int) -> dict:
    """Dispatch to the correct loader. Returns stats dict."""
    if source == "hf_docs":
        from ingestion.loaders.hf_docs import load_hf_docs  # noqa: PLC0415
        return load_hf_docs(conn=conn, chroma=chroma, bm25=bm25, limit=limit)
    if source == "hf_blog":
        from ingestion.loaders.hf_blog import load_hf_blog  # noqa: PLC0415
        return load_hf_blog(conn=conn, chroma=chroma, bm25=bm25, limit=limit)
    if source == "hf_papers":
        from ingestion.loaders.hf_papers import load_hf_papers  # noqa: PLC0415
        return load_hf_papers(conn=conn, chroma=chroma, bm25=bm25, limit=limit)
    if source == "hf_cookbook":
        from ingestion.loaders.hf_cookbook import load_hf_cookbook  # noqa: PLC0415
        return load_hf_cookbook(conn=conn, chroma=chroma, bm25=bm25, limit=limit)
    if source == "hf_api_ref":
        from ingestion.loaders.hf_api_ref import load_hf_api_ref  # noqa: PLC0415
        return load_hf_api_ref(conn=conn, chroma=chroma, bm25=bm25, limit=limit)
    raise ValueError(f"unknown source: {source!r}")


def smoke_one_source(source: str, limit: int, conn, chroma, bm25) -> int:
    """Smoke-test a single source against already-open stores. Returns 0/1."""
    src_type = _SOURCE_TYPE[source]
    print(f"\n=== Smoke test: source={source}, limit={limit} ===\n")

    started = time.time()
    try:
        stats = _run_loader(source, conn, chroma, bm25, limit)
    except Exception as e:  # noqa: BLE001
        return _fail(f"{source}: loader raised {type(e).__name__}: {e}")

    # --- Sample IDs from ChromaDB for this source ---
    # Filter by source_type so we only sample chunks from this source.
    try:
        sample_raw = chroma._collection.get(  # type: ignore[attr-defined]
            where={"source_type": src_type},
            limit=_SAMPLE_SIZE,
        )
        sample_ids = sample_raw.get("ids", [])
    except Exception:  # noqa: BLE001
        # Older Chroma versions may not support `where` on .get() — fall back.
        sample_raw = chroma._collection.get(limit=_SAMPLE_SIZE)  # type: ignore[attr-defined]
        sample_ids = sample_raw.get("ids", [])

    if not sample_ids:
        return _fail(f"{source}: no chunks in ChromaDB after ingestion")

    # --- Verify each sampled id is in BOTH stores ---
    for cid in sample_ids:
        if cid not in bm25._id_index:  # noqa: SLF001
            return _fail(
                f"{source}: chunk_id {cid!r} present in ChromaDB but NOT in "
                f"bm25 — stores have drifted; §4.12 consistency violated"
            )

    # --- §4.12 consistency check (cross-source totals) ---
    chroma_n = chroma.count()
    bm25_n = bm25.count()
    sql_n = conn.execute(
        "SELECT COALESCE(SUM(chunk_count), 0) FROM ingested_documents "
        "WHERE source_type = ?",
        (src_type,),
    ).fetchone()[0]
    # Note: chroma_n / bm25_n are cumulative (all sources loaded so far).
    # We compare only the SQL per-source count against the per-source
    # contribution (chunks_added), since the stores accumulate.
    chunks_added = stats.get("chunks_added", 0)
    if chunks_added == 0 and stats.get("docs_ingested", 0) == 0:
        print(f"  (all {limit} docs were already cached — skipping new-chunk checks)")
    elif sql_n == 0:
        return _fail(
            f"{source}: state_db shows 0 chunks for source_type={src_type!r} "
            f"but loader reported {chunks_added} chunks_added"
        )

    elapsed = time.time() - started

    # --- Stats block ---
    print(f"source:             {source}")
    print(f"docs_processed:     {stats.get('docs_seen', 0)}")
    print(f"docs_ingested:      {stats.get('docs_ingested', 0)}")
    print(f"docs_skipped:       {stats.get('docs_skipped', 0)}")
    print(f"docs_cleaned:       {stats.get('docs_cleaned', 0)}")
    print(f"chunks_written:     {chunks_added}")
    print(f"dedup_skipped:      {stats.get('chunks_dropped_l2_dedup', 0)}")
    print(f"state_db_source_n:  {sql_n}")
    print(f"chroma_total:       {chroma_n}")
    print(f"bm25_total:         {bm25_n}")
    print(f"sample_chunk_ids:   {sample_ids}")
    print(f"elapsed_seconds:    {elapsed:.2f}")
    print()

    return 0


def smoke_hf_docs(limit: int) -> int:
    """Run the hf_docs smoke test (backward-compat entrypoint). Returns 0/1."""
    _setup_env()

    from config import settings  # noqa: PLC0415
    from storage import state_db  # noqa: PLC0415
    from storage.bm25_store import get_bm25_store  # noqa: PLC0415
    from storage.chroma_store import get_chroma_store  # noqa: PLC0415

    settings.ensure_data_dirs()
    state_db.init_db()

    chroma = get_chroma_store()
    bm25 = get_bm25_store()

    with state_db.get_conn() as conn:
        rc = smoke_one_source("hf_docs", limit, conn, chroma, bm25)
        if rc != 0:
            return rc

        # §4.12 pairwise consistency (total store counts)
        chroma_n = chroma.count()
        bm25_n = bm25.count()
        sql_n = conn.execute(
            "SELECT COALESCE(SUM(chunk_count), 0) FROM ingested_documents "
            "WHERE source_type='docs'"
        ).fetchone()[0]
        max_n = max(chroma_n, bm25_n, sql_n)
        if max_n == 0:
            return _fail("all stores empty after ingestion — pipeline produced nothing")

        pairs = [
            ("chroma vs state_db", chroma_n, sql_n),
            ("bm25 vs state_db",   bm25_n,   sql_n),
            ("chroma vs bm25",     chroma_n,  bm25_n),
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


def smoke_all(limit: int) -> int:
    """Run smoke test for all 5 sources. Returns 0 if all pass, 1 if any fail."""
    _setup_env()

    from config import settings  # noqa: PLC0415
    from storage import state_db  # noqa: PLC0415
    from storage.bm25_store import get_bm25_store  # noqa: PLC0415
    from storage.chroma_store import get_chroma_store  # noqa: PLC0415

    settings.ensure_data_dirs()
    state_db.init_db()

    chroma = get_chroma_store()
    bm25 = get_bm25_store()

    failed: list[str] = []
    with state_db.get_conn() as conn:
        for source in _ALL_SOURCES:
            rc = smoke_one_source(source, limit, conn, chroma, bm25)
            if rc != 0:
                failed.append(source)

        # Final §4.12 pairwise check across all sources combined
        chroma_n = chroma.count()
        bm25_n = bm25.count()
        sql_total = conn.execute(
            "SELECT COALESCE(SUM(chunk_count), 0) FROM ingested_documents"
        ).fetchone()[0]

    print("=" * 50)
    print(f"TOTAL: chroma={chroma_n}  bm25={bm25_n}  state_db={sql_total}")
    if failed:
        print(f"FAILED sources: {', '.join(failed)}", file=sys.stderr)
        return 1

    max_n = max(chroma_n, bm25_n, sql_total)
    if max_n > 0:
        pairs = [
            ("chroma vs state_db", chroma_n, sql_total),
            ("bm25 vs state_db",   bm25_n,   sql_total),
            ("chroma vs bm25",     chroma_n,  bm25_n),
        ]
        for label, a, b in pairs:
            if not _within_tolerance(a, b, max_n):
                tol = max(1, int(max_n * _CONSISTENCY_TOLERANCE_PCT))
                return _fail(
                    f"§4.12 consistency: {label} differ by {abs(a - b)} "
                    f"(tolerance {tol} = 1% of max count {max_n})"
                )

    print("OK — all-source smoke test passed")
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
        choices=_ALL_SOURCES + ["all"],
        default="hf_docs",
        help=(
            "Source to smoke-test. 'all' runs all 5 sources sequentially "
            "(default: hf_docs)."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Max documents to ingest per source (default: 5).",
    )
    args = parser.parse_args()

    if args.source == "all":
        return smoke_all(args.limit)
    if args.source == "hf_docs":
        return smoke_hf_docs(args.limit)
    # Single non-docs source: use the shared all-source infrastructure
    _setup_env()
    from config import settings  # noqa: PLC0415
    from storage import state_db  # noqa: PLC0415
    from storage.bm25_store import get_bm25_store  # noqa: PLC0415
    from storage.chroma_store import get_chroma_store  # noqa: PLC0415

    settings.ensure_data_dirs()
    state_db.init_db()
    chroma = get_chroma_store()
    bm25 = get_bm25_store()
    with state_db.get_conn() as conn:
        rc = smoke_one_source(args.source, args.limit, conn, chroma, bm25)
    if rc == 0:
        print("OK — smoke test passed")
    return rc


if __name__ == "__main__":
    sys.exit(main())
