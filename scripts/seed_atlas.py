"""Seed MongoDB Atlas with the G0 procedural graph.

Usage:
  MONGODB_URI=... python -m scripts.seed_atlas
  MONGODB_URI=... python -m scripts.seed_atlas --reset
  MONGODB_URI=... python -m scripts.seed_atlas --reset --reset-history

``--reset`` rewrites the graph collections only. Traces and rejected edits are
kept unless ``--reset-history`` is passed as well.
"""

from __future__ import annotations

import argparse
import os
import sys

from graph.seed import build_g0
from graph.store import GraphStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Seed EvoGraph Atlas with G0")
    parser.add_argument(
        "--reset",
        action="store_true",
        help=(
            "Overwrite an existing live graph (refused by default). "
            "Clears nodes/edges/graph_meta/graph_versions; traces and "
            "rejected_edits are preserved."
        ),
    )
    parser.add_argument(
        "--reset-history",
        action="store_true",
        help=(
            "Also delete traces and rejected_edits. Requires --reset. "
            "Destroys evaluation history and rejection memory."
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

    if not os.environ.get("MONGODB_URI"):
        print("error: MONGODB_URI is required", file=sys.stderr)
        return 1

    store = GraphStore()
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
