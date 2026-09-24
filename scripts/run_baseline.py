"""Compare no-guidance vs guided G0 on the held-out test split.

Usage:
  # Offline demo (RuleBasedModel — explicit fallback, not production default):
  python -m scripts.run_baseline --offline

  # Production OpenRouter (requires OPENROUTER_API_KEY):
  MONGODB_URI=... OPENROUTER_API_KEY=... python -m scripts.run_baseline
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
from harness.llm import OpenRouterClient, RuleBasedModel
from harness.solver import run_episode

FIXTURES = Path(__file__).resolve().parent.parent / "env" / "fixtures"


def _load_test_tasks() -> list[dict[str, Any]]:
    with (FIXTURES / "tasks.json").open(encoding="utf-8") as f:
        tasks = json.load(f)
    return [t for t in tasks if t.get("split") == "test"]


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _summarize(label: str, traces: list[Any]) -> dict[str, Any]:
    scores = [float(t.score) for t in traces]
    steps = [float(t.steps) for t in traces]
    tokens = [float(t.tokens) for t in traces]
    blocks = sum(int(t.enforced_blocks) for t in traces)
    hits = sum(int(t.guidance_cache_hits) for t in traces)
    return {
        "label": label,
        "n": len(traces),
        "mean_score": _mean(scores),
        "mean_steps": _mean(steps),
        "mean_tokens": _mean(tokens),
        "enforced_blocks": blocks,
        "guidance_cache_hits": hits,
        "per_task": [
            {
                "task_id": t.task_id,
                "score": t.score,
                "steps": t.steps,
                "tokens": t.tokens,
                "outcome": t.outcome,
                "enforced_blocks": t.enforced_blocks,
                "guidance_cache_hits": t.guidance_cache_hits,
            }
            for t in traces
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Baseline: no-guidance vs guided G0 on test tasks"
    )
    p.add_argument(
        "--offline",
        action="store_true",
        help=(
            "Use RuleBasedModel (explicit demo/test fallback). "
            "Default requires OPENROUTER_API_KEY."
        ),
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("baseline_metrics.json"),
        help="Where to write metrics JSON",
    )
    p.add_argument(
        "--mongodb-uri",
        default=None,
        help="Override MONGODB_URI (required unless --memory-db for offline)",
    )
    p.add_argument(
        "--memory-db",
        action="store_true",
        help="Use mongomock instead of Atlas (offline/local only)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.offline:
        solver_model: Any = RuleBasedModel()
        guidance_model: Any = RuleBasedModel()
        print(
            "using RuleBasedModel (explicit --offline demo/test fallback)",
            file=sys.stderr,
        )
    else:
        if not os.environ.get("OPENROUTER_API_KEY"):
            print(
                "error: OPENROUTER_API_KEY is required "
                "(pass --offline for RuleBasedModel demo)",
                file=sys.stderr,
            )
            return 1
        solver_model = OpenRouterClient()
        guidance_model = OpenRouterClient()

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

    graph = build_g0()
    store.seed(graph, reset=True, reset_history=True)
    cache = GuidanceCache(store)
    tasks = _load_test_tasks()

    def run_split(use_guidance: bool) -> list[Any]:
        traces = []
        for t in tasks:
            # Fresh world + (for offline) fresh rule model state per episode
            model = RuleBasedModel() if args.offline else solver_model
            gmodel = RuleBasedModel() if args.offline else guidance_model
            tr = run_episode(
                t["id"],
                graph,
                world=World(),
                model=model,
                guidance_model=gmodel,
                store=store,
                cache=cache,
                use_guidance=use_guidance,
            )
            traces.append(tr)
        return traces

    print("running no-guidance baseline on test split…", file=sys.stderr)
    baseline = run_split(use_guidance=False)
    print("running guided G0 on test split…", file=sys.stderr)
    guided = run_split(use_guidance=True)

    report = {
        "no_guidance": _summarize("no_guidance", baseline),
        "guided_g0": _summarize("guided_g0", guided),
        "offline": bool(args.offline),
        "graph_version": graph.version,
        "n_test": len(tasks),
    }

    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
