"""Seed the SQLite database with the G0 procedural graph.

Usage:
  python -m scripts.seed_atlas
  EVOGRAPH_DB=./data/evograph.db python -m scripts.seed_atlas --reset
  python -m scripts.seed_atlas --reset --reset-history

``--reset`` rewrites graph tables only. Traces and rejected edits are kept
unless ``--reset-history`` is passed as well.
"""

from __future__ import annotations

import argparse
import sys

from graph.seed import build_g0
from graph.store import GraphStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Seed EvoGraph SQLite with G0")
    parser.add_argument(
        "--db-path",
        default=None,
        help="SQLite file (default: EVOGRAPH_DB or ./data/evograph.db)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help=(
            "Overwrite an existing live graph (refused by default). "
            "Clears graph tables; traces and rejected_edits are preserved."
        ),
    )
    parser.add_argument(
        "--reset-history",
        action="store_true",
        help=(
            "Also delete traces, evolve rounds, and rejected_edits. "
            "Requires --reset."
        ),
    )
    parser.add_argument(
        "--val-score",
        type=float,
        default=0.0,
        help="Initial validation score recorded on live meta",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    store = GraphStore(db_path=args.db_path) if args.db_path else GraphStore()
    g0 = build_g0()
    try:
        live = store.seed(
            g0,
            val_score=args.val_score,
            reset=args.reset,
            reset_history=args.reset_history,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"seeded live graph version={live.version} "
        f"nodes={len(live.nodes)} edges={len(live.edges)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())