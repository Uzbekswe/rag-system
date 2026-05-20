#!/usr/bin/env python3
"""§4.12 cross-store consistency checker — standalone script.

Checks that the three stores agree on chunk counts within ±1% tolerance:
    chroma.count() ≈ SUM(ingested_documents.chunk_count) ≈ bm25.count()

Usage:
    python scripts/consistency_check.py
    python scripts/consistency_check.py --tolerance 0.02   # 2% tolerance

Exit codes:
    0  all counts consistent (within tolerance)
    1  any pair of counts exceeds tolerance, or any store is empty
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def check_consistency(tolerance: float = 0.01) -> bool:
    """Check §4.12 cross-store consistency.

    Args:
        tolerance: Maximum allowed relative difference between any two store
                   counts, as a fraction (e.g. 0.01 = 1%). The absolute
                   tolerance floor is 1 chunk (handles small-N cases).

    Returns:
        True if all three counts are within tolerance of each other.
        Prints a clear pass/fail report with all three counts and deltas
        to stdout. Failures are also printed to stderr.
    """
    import os  # noqa: PLC0415
    os.environ.setdefault("CONTEXTUAL_RETRIEVAL_ENABLED", "false")

    from config import settings  # noqa: PLC0415
    from storage import state_db  # noqa: PLC0415
    from storage.bm25_store import get_bm25_store  # noqa: PLC0415
    from storage.chroma_store import get_chroma_store  # noqa: PLC0415

    settings.ensure_data_dirs()
    state_db.init_db()

    chroma = get_chroma_store()
    bm25 = get_bm25_store()

    chroma_n = chroma.count()
    bm25_n = bm25.count()

    with state_db.get_conn() as conn:
        sql_n = conn.execute(
            "SELECT COALESCE(SUM(chunk_count), 0) FROM ingested_documents"
        ).fetchone()[0]

        # Per-source breakdown for diagnostics
        rows = conn.execute(
            "SELECT source_type, COUNT(*) AS docs, COALESCE(SUM(chunk_count), 0) AS chunks "
            "FROM ingested_documents GROUP BY source_type ORDER BY source_type"
        ).fetchall()

    print("=== §4.12 Cross-Store Consistency Check ===")
    print()
    print(f"  chroma_count:    {chroma_n}")
    print(f"  bm25_count:      {bm25_n}")
    print(f"  state_db_total:  {sql_n}")
    print()

    if rows:
        print("  Per-source breakdown (state_db):")
        for source_type, doc_count, chunk_count in rows:
            print(f"    {source_type:<12}  docs={doc_count}  chunks={chunk_count}")
        print()

    max_n = max(chroma_n, bm25_n, sql_n)

    if max_n == 0:
        print("FAIL: all stores are empty — nothing has been ingested yet", file=sys.stderr)
        print("RESULT: FAIL (all stores empty)")
        return False

    # Absolute tolerance floor: 1 chunk (small-N safety)
    tol_abs = max(1, int(max_n * tolerance))
    print(f"  tolerance:       ±{tol_abs} chunks ({tolerance:.1%} of {max_n})")
    print()

    pairs = [
        ("chroma vs state_db", chroma_n, sql_n),
        ("bm25   vs state_db", bm25_n,   sql_n),
        ("chroma vs bm25",     chroma_n,  bm25_n),
    ]

    all_ok = True
    for label, a, b in pairs:
        delta = abs(a - b)
        ok = delta <= tol_abs
        status = "OK  " if ok else "FAIL"
        print(f"  [{status}] {label}: delta={delta} (limit={tol_abs})")
        if not ok:
            all_ok = False

    print()
    if all_ok:
        print("RESULT: PASS — all stores consistent")
    else:
        failed_pairs = [
            f"{label} differ by {abs(a - b)} (limit {tol_abs})"
            for label, a, b in pairs
            if abs(a - b) > tol_abs
        ]
        msg = "§4.12 consistency violated: " + "; ".join(failed_pairs)
        print(f"RESULT: FAIL — {msg}", file=sys.stderr)
        print(f"RESULT: FAIL — {msg}")

    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="consistency_check.py",
        description=(
            "Check §4.12 cross-store consistency: chroma, bm25, and state_db "
            "chunk counts must agree within tolerance."
        ),
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.01,
        metavar="FRAC",
        help=(
            "Maximum allowed relative difference between any two store counts, "
            "as a fraction (default: 0.01 = 1%%). Floor: 1 chunk."
        ),
    )
    args = parser.parse_args()

    passed = check_consistency(tolerance=args.tolerance)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
