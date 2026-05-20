#!/usr/bin/env python3
"""Offline ingestion orchestrator — runs all 5 loaders sequentially.

Usage:
    python ingestion/run_ingestion.py
    python ingestion/run_ingestion.py --sources hf_docs hf_blog
    python ingestion/run_ingestion.py --sources all --limit 100

Each source is run in order. If one fails the error is logged and the
remaining sources still run. Exit code 0 = all succeeded, 1 = any failed.

Stats printed per source and as a final summary row.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_ALL_SOURCES = ["hf_docs", "hf_blog", "hf_papers", "hf_cookbook", "hf_api_ref"]


def _load_source(
    source: str,
    conn,
    chroma,
    bm25,
    limit: int | None,
) -> dict[str, int]:
    """Dispatch to the correct loader and return its stats dict."""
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


def _print_stats(source: str, stats: dict[str, int], elapsed: float) -> None:
    print(f"\n--- {source} ---")
    print(f"  docs_ingested:   {stats.get('docs_ingested', 0)}")
    print(f"  chunks_written:  {stats.get('chunks_added', 0)}")
    print(f"  dedup_skipped:   {stats.get('chunks_dropped_l2_dedup', 0)}")
    print(f"  docs_skipped:    {stats.get('docs_skipped', 0)}")
    print(f"  elapsed_s:       {elapsed:.1f}")


def run(sources: list[str], limit: int | None) -> int:
    """Run the requested sources sequentially. Returns exit code."""
    import os  # noqa: PLC0415
    # Keep contextual retrieval off during bulk ingestion unless explicitly
    # enabled via env — VESSL backend is a separate batch job.
    os.environ.setdefault("CONTEXTUAL_RETRIEVAL_ENABLED", "false")

    from config import settings  # noqa: PLC0415
    from storage import state_db  # noqa: PLC0415
    from storage.bm25_store import get_bm25_store  # noqa: PLC0415
    from storage.chroma_store import get_chroma_store  # noqa: PLC0415

    settings.ensure_data_dirs()
    state_db.init_db()

    chroma = get_chroma_store()
    bm25 = get_bm25_store()

    total_ingested = 0
    total_chunks = 0
    total_dedup = 0
    failed: list[str] = []

    print(f"Starting ingestion: sources={sources}, limit={limit}")

    with state_db.get_conn() as conn:
        for source in sources:
            print(f"\n[{source}] starting…", flush=True)
            t0 = time.time()
            try:
                stats = _load_source(source, conn, chroma, bm25, limit)
                elapsed = time.time() - t0
                _print_stats(source, stats, elapsed)
                total_ingested += stats.get("docs_ingested", 0)
                total_chunks += stats.get("chunks_added", 0)
                total_dedup += stats.get("chunks_dropped_l2_dedup", 0)
            except Exception as exc:  # noqa: BLE001
                elapsed = time.time() - t0
                print(
                    f"\n[{source}] FAILED after {elapsed:.1f}s: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                failed.append(source)

    print("\n" + "=" * 50)
    print("SUMMARY")
    print(f"  sources_run:     {len(sources)}")
    print(f"  sources_failed:  {len(failed)}")
    print(f"  docs_ingested:   {total_ingested}")
    print(f"  chunks_written:  {total_chunks}")
    print(f"  dedup_skipped:   {total_dedup}")
    if failed:
        print(f"  failed_sources:  {', '.join(failed)}")
    print("=" * 50)

    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="run_ingestion.py",
        description="Run offline ingestion for one or more HF sources.",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["all"],
        metavar="SOURCE",
        help=(
            "Sources to ingest. Pass 'all' for all five, or one or more of: "
            f"{', '.join(_ALL_SOURCES)}. Default: all."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap rows per source (smoke tests / partial runs). Default: no limit.",
    )
    args = parser.parse_args()

    if args.sources == ["all"]:
        sources = _ALL_SOURCES
    else:
        unknown = [s for s in args.sources if s not in _ALL_SOURCES and s != "all"]
        if unknown:
            parser.error(
                f"unknown source(s): {', '.join(unknown)}. "
                f"Valid: all, {', '.join(_ALL_SOURCES)}"
            )
        sources = []
        for s in args.sources:
            if s == "all":
                sources.extend(_ALL_SOURCES)
            else:
                sources.append(s)

    return run(sources, args.limit)


if __name__ == "__main__":
    sys.exit(main())
