"""Recorded demo helper (PLAN Task 8).

Runs the canonical offline demo path and prints a step-by-step script for the DBMS course project demo.

Usage:
  python -m scripts.export_demo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from graph.cache import GuidanceCache
from graph.seed import build_g0
from graph.store import GraphStore
from harness.evolve import run_round
from harness.llm import RuleBasedModel
from harness.refiner import DeterministicRefiner
from harness.scoring import mean_score
from harness.solver import run_episode
from scripts.run_evolve import _load_tasks


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EvoGraph demo export + manifest")
    p.add_argument("--db-path", default=None, help="SQLite path")
    p.add_argument("--out", type=Path, default=Path("demo_manifest.json"))
    args = p.parse_args(argv)

    store = GraphStore(db_path=args.db_path) if args.db_path else GraphStore()

    store.seed(build_g0(), reset=True, reset_history=True)
    cache = GuidanceCache(store)
    model = RuleBasedModel()
    refiner = DeterministicRefiner()

    demo_task = "test-refund-001"

    def run_split(split: str, graph, **kwargs):
        traces = []
        for t in _load_tasks(split):
            rb = RuleBasedModel()
            rb.bind_task(t)
            traces.append(
                run_episode(
                    t["id"],
                    graph,
                    model=rb,
                    guidance_model=rb,
                    store=store,
                    cache=cache,
                    use_guidance=True,
                    persist=True,
                    round_id=kwargs.get("round_id", 0),
                )
            )
        return traces

    g0 = store.load_live()
    fail_trace = run_episode(
        demo_task,
        g0,
        model=RuleBasedModel(),
        guidance_model=RuleBasedModel(),
        store=store,
        cache=cache,
        use_guidance=True,
        persist=True,
    )
    v0_test = mean_score(run_split("test", g0, round_id=0))

    round1 = run_round(
        store=store,
        refiner=refiner,
        run_split=run_split,
        model=model,
        cache=cache,
        round_id=1,
    )

    live = store.load_live()
    pass_trace = run_episode(
        demo_task,
        live,
        model=RuleBasedModel(),
        guidance_model=RuleBasedModel(),
        store=store,
        cache=cache,
        use_guidance=True,
        persist=True,
        round_id=1,
    )
    v1_test = mean_score(run_split("test", live, round_id=1))

    enforced = [e.model_dump(by_alias=True) for e in live.edges if e.enforced]

    manifest = {
        "demo_task": demo_task,
        "steps_for_recording": [
            "1. Open dashboard — show G0 skeleton graph",
            f"2. Run {demo_task} on v0 — show fail trace (score={fail_trace.score})",
            "3. POST /evolve/round — graph grows; red enforced edge appears",
            f"4. Re-run {demo_task} — pass (score={pass_trace.score})",
            "5. Click enforced edge — show condition/pitfalls/enforced flag",
            "6. Metrics / analytics — val/test curves and blocked transitions",
        ],
        "v0": {"test_mean": v0_test, "demo_fail_score": fail_trace.score},
        "round1": round1.__dict__,
        "v1": {"test_mean": v1_test, "demo_pass_score": pass_trace.score},
        "delta_test": v1_test - v0_test,
        "enforced_edges": enforced,
        "sqlite_tables": [
            "graph_node",
            "graph_edge",
            "graph_version",
            "execution",
            "execution_step",
            "enforcer_decision",
            "evolve_round",
            "rejected_edit",
            "guidance_cache",
        ],
    }

    args.out.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(json.dumps(manifest, indent=2, default=str))
    print(f"wrote {args.out}", file=sys.stderr)

    if round1.status != "committed" or v1_test <= v0_test:
        print("warning: demo did not show test improvement", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
