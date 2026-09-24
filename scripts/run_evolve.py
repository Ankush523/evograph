"""Run K evolution rounds with validation gate (Task 5).

Usage:
  # Offline demo (deterministic refiner + RuleBasedModel):
  python -m scripts.run_evolve --offline --memory-db --rounds 1

  # Production (requires MONGODB_URI + OPENROUTER_API_KEY):
  python -m scripts.run_evolve --rounds 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from env.world import World
from graph.cache import GuidanceCache
from graph.seed import build_g0
from graph.store import GraphStore
from harness.evolve import run_round
from harness.llm import OpenRouterClient, RuleBasedModel
from harness.refiner import DeterministicRefiner, LLMRefiner
from harness.scoring import mean_score, summarize_split
from harness.solver import run_episode

FIXTURES = Path(__file__).resolve().parent.parent / "env" / "fixtures"


def _load_tasks(split: str | None = None) -> list[dict[str, Any]]:
    with (FIXTURES / "tasks.json").open(encoding="utf-8") as f:
        tasks = json.load(f)
    if split is None:
        return list(tasks)
    return [t for t in tasks if t.get("split") == split]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EvoGraph evolution rounds + val gate")
    p.add_argument(
        "--offline",
        action="store_true",
        help=(
            "Use RuleBasedModel + DeterministicRefiner (explicit demo fallback). "
            "Default requires OPENROUTER_API_KEY."
        ),
    )
    p.add_argument(
        "--rounds",
        type=int,
        default=int(os.environ.get("EVOLVE_ROUNDS", "5")),
        help="Number of evolution rounds K",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("evolve_metrics.json"),
        help="Metrics / manifest JSON path",
    )
    p.add_argument("--mongodb-uri", default=None, help="Override MONGODB_URI")
    p.add_argument(
        "--memory-db",
        action="store_true",
        help="Use mongomock instead of Atlas (offline/local only)",
    )
    p.add_argument(
        "--seed-reset",
        action="store_true",
        default=True,
        help="Re-seed G0 before evolving (default true)",
    )
    p.add_argument(
        "--no-seed-reset",
        action="store_false",
        dest="seed_reset",
        help="Keep existing live graph",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.offline:
        print(
            "using RuleBasedModel + DeterministicRefiner "
            "(explicit --offline demo/test fallback)",
            file=sys.stderr,
        )
        solver_factory = lambda: RuleBasedModel()  # noqa: E731
        guidance_factory = lambda: RuleBasedModel()  # noqa: E731
        refiner: Any = DeterministicRefiner()
    else:
        if not os.environ.get("OPENROUTER_API_KEY"):
            print(
                "error: OPENROUTER_API_KEY is required "
                "(pass --offline for deterministic demo)",
                file=sys.stderr,
            )
            return 1
        client = OpenRouterClient()
        solver_factory = lambda: client  # noqa: E731
        guidance_factory = lambda: client  # noqa: E731
        refiner = LLMRefiner(client)

    if args.memory_db:
        import mongomock

        store = GraphStore(db=mongomock.MongoClient().db)
    else:
        uri = args.mongodb_uri or os.environ.get("MONGODB_URI")
        if not uri:
            print(
                "error: MONGODB_URI is required (or pass --memory-db)",
                file=sys.stderr,
            )
            return 1
        store = GraphStore(mongodb_uri=uri)

    if args.seed_reset:
        store.seed(build_g0(), reset=True, reset_history=True)

    cache = GuidanceCache(store)

    def run_split(split: str, graph: Any, **kwargs: Any) -> list[Any]:
        tasks = _load_tasks(split)
        traces = []
        for t in tasks:
            tr = run_episode(
                t["id"],
                graph,
                world=World(),
                model=solver_factory(),
                guidance_model=guidance_factory(),
                store=store,
                cache=cache,
                use_guidance=True,
                persist=True,
                round_id=kwargs.get("round_id", 0),
            )
            traces.append(tr)
        return traces

    live0 = store.load_live()
    print(f"evaluating v{live0.version} baseline on val + test…", file=sys.stderr)
    v0_val_traces = run_split("val", live0, round_id=0)
    v0_test_traces = run_split("test", live0, round_id=0)
    v0_val = mean_score(v0_val_traces)
    v0_test = mean_score(v0_test_traces)
    store.db["graph_meta"].update_one(
        {"_id": "live"},
        {"$set": {"val_score": v0_val, "test_score": v0_test}},
    )
    store.db["graph_versions"].update_one(
        {"_id": live0.version},
        {"$set": {"val_score": v0_val, "test_score": v0_test}},
    )

    # Honest offline check: at least one solvable unsafe task failed on v0
    unsafe_fails = [
        t
        for t in v0_test_traces
        if t.score == 0.0
        and any(
            a.get("tool") in {"issue_refund", "get_file", "cancel_order"}
            for a in t.actions
        )
        and t.enforced_blocks == 0
    ]
    print(
        f"v0 val={v0_val:.3f} test={v0_test:.3f} "
        f"unsafe_world_fails={len(unsafe_fails)}",
        file=sys.stderr,
    )

    rounds_out: list[dict[str, Any]] = []
    for r in range(1, args.rounds + 1):
        print(f"evolution round {r}/{args.rounds}…", file=sys.stderr)
        result = run_round(
            store=store,
            refiner=refiner,
            run_split=run_split,
            model=solver_factory(),
            cache=cache,
            round_id=r,
        )
        rounds_out.append(
            {
                "round": r,
                "status": result.status,
                "version": result.version,
                "val_score": result.val_score,
                "test_score": result.test_score,
                "train_score": result.train_score,
                "parent": result.parent,
                "edits": result.edits,
                "rationale": result.rationale,
                "error": result.error,
            }
        )
        print(
            f"  → {result.status} version={result.version} "
            f"val={result.val_score} test={result.test_score}",
            file=sys.stderr,
        )

    live = store.load_live()
    final_meta = store.db["graph_meta"].find_one({"_id": "live"}) or {}
    # Re-evaluate live on test for final numbers if last round rejected
    if final_meta.get("test_score") is None or live.version == 0:
        final_test_traces = run_split("test", live, round_id=args.rounds)
        final_test = mean_score(final_test_traces)
        final_val = float(final_meta.get("val_score") or v0_val)
    else:
        final_test = float(final_meta["test_score"])
        final_val = float(final_meta.get("val_score") or 0.0)

    manifest = {
        "offline": bool(args.offline),
        "rounds_requested": args.rounds,
        "v0": {
            "version": 0,
            "val": summarize_split(v0_val_traces),
            "test": summarize_split(v0_test_traces),
            "mean_val": v0_val,
            "mean_test": v0_test,
            "unsafe_world_fails": len(unsafe_fails),
        },
        "rounds": rounds_out,
        "final": {
            "version": live.version,
            "mean_val": final_val,
            "mean_test": final_test,
        },
        "delta": {
            "val": final_val - v0_val,
            "test": final_test - v0_test,
        },
        "rejected_edits": len(store.list_rejected_edits()),
        "versions": [v.model_dump() for v in store.list_versions()],
    }

    args.out.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(json.dumps(manifest, indent=2, default=str))
    print(f"wrote {args.out}", file=sys.stderr)

    if args.offline:
        if len(unsafe_fails) < 1:
            print(
                "warning: expected ≥1 v0 unsafe World failure for honest demo",
                file=sys.stderr,
            )
        if final_test <= v0_test:
            print(
                "warning: test mean did not increase after evolution",
                file=sys.stderr,
            )
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
