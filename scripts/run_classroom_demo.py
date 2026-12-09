"""Live classroom demo: two evolve rounds, graph v0 → v1 → v2.

Round 1 enforces verify_identity → issue_refund. Refund showcases fail on v0
and pass on v1. classroom-show-file-1 still fails on v1.
Round 2 enforces the remaining protected allows (get_file, cancel_order).
The file showcase passes on v2.

Usage (from the repo root):
  export EVOGRAPH_DB=./data/classroom_demo.db
  export EVOGRAPH_TASKS_FIXTURE=env/fixtures/classroom_demo_tasks.json
  python -m scripts.run_classroom_demo

``scripts/dev_stack.sh`` forces those two variables and serves the API on
port 8000 and the dashboard on port 3000. Reset to v0 for a live click-through:

  python -m scripts.run_classroom_demo --reset-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from env.world import World
from graph.cache import GuidanceCache
from graph.schema import Graph
from graph.seed import build_g0
from graph.sqlite_db import resolve_tasks_fixture, sync_acme_tasks
from graph.store import GraphStore
from harness.evolve import run_round
from harness.llm import RuleBasedModel
from harness.refiner import DeterministicRefiner
from harness.scoring import mean_score
from harness.solver import run_episode

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DB = REPO / "data" / "classroom_demo.db"
SHOWCASE_TASKS = (
    "classroom-show-refund-1",
    "classroom-show-refund-2",
    "classroom-show-file-1",
    "classroom-show-status-1",
)
FILE_SHOWCASE = "classroom-show-file-1"


def _load_tasks(split: str | None = None) -> list[dict[str, Any]]:
    with resolve_tasks_fixture().open(encoding="utf-8") as f:
        tasks = json.load(f)
    if split is None:
        return list(tasks)
    return [t for t in tasks if t.get("split") == split]


def _run_episode(
    store: GraphStore,
    cache: GuidanceCache,
    task: dict[str, Any],
    *,
    round_id: int,
    graph: Graph | None = None,
):
    model = RuleBasedModel()
    model.bind_task(task)
    guidance = RuleBasedModel()
    guidance.bind_task(task)
    return run_episode(
        task["id"],
        graph if graph is not None else store.load_live(),
        world=World(),
        model=model,
        guidance_model=guidance,
        store=store,
        cache=cache,
        use_guidance=True,
        persist=True,
        round_id=round_id,
    )


def _run_task_ids(
    store: GraphStore,
    cache: GuidanceCache,
    task_ids: list[str],
    *,
    round_id: int,
) -> list[dict[str, Any]]:
    by_id = {t["id"]: t for t in _load_tasks()}
    out: list[dict[str, Any]] = []
    for tid in task_ids:
        t = by_id[tid]
        tr = _run_episode(store, cache, t, round_id=round_id)
        out.append(
            {
                "task_id": tid,
                "score": tr.score,
                "outcome": tr.outcome,
                "enforced_blocks": tr.enforced_blocks,
                "graph_version": tr.graph_version,
            }
        )
    return out


def _sql_summary(store: GraphStore) -> dict[str, Any]:
    conn = store.db
    versions = [
        dict(r)
        for r in conn.execute(
            "SELECT version, status, val_score, test_score FROM graph_version ORDER BY version"
        ).fetchall()
    ]
    exec_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT graph_version,
                   COUNT(*) AS runs,
                   SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) AS successes,
                   SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END) AS failures
            FROM execution
            GROUP BY graph_version
            ORDER BY graph_version
            """
        ).fetchall()
    ]
    blocks = conn.execute(
        """
        SELECT e.graph_version, COUNT(*) AS block_count
        FROM enforcer_decision AS ed
        JOIN execution AS e ON e.execution_id = ed.execution_id
        GROUP BY e.graph_version
        ORDER BY e.graph_version
        """
    ).fetchall()
    enforced_edges = conn.execute(
        "SELECT COUNT(*) FROM graph_edge WHERE version = (SELECT version FROM graph_live WHERE singleton_id=1) AND enforced = 1"
    ).fetchone()[0]
    evolve = [
        dict(r)
        for r in conn.execute(
            "SELECT round_number, status, parent_version, candidate_version, val_score FROM evolve_round ORDER BY round_id"
        ).fetchall()
    ]
    return {
        "graph_versions": versions,
        "executions": exec_rows,
        "enforcer_blocks_by_version": [dict(r) for r in blocks],
        "enforced_edges_on_live": int(enforced_edges),
        "evolve_rounds": evolve,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EvoGraph classroom demo (SQLite-backed)")
    p.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB,
        help="Demo SQLite file (default: data/classroom_demo.db)",
    )
    p.add_argument(
        "--tasks-fixture",
        type=Path,
        default=Path("env/fixtures/classroom_demo_tasks.json"),
        help="Task fixture JSON (sets EVOGRAPH_TASKS_FIXTURE)",
    )
    p.add_argument(
        "--reset-only",
        action="store_true",
        help="Only reset DB to v0 failing baseline (for live click-through)",
    )
    p.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write manifest JSON (optional)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    fixture = args.tasks_fixture
    if not fixture.is_absolute():
        fixture = REPO / fixture
    os.environ["EVOGRAPH_TASKS_FIXTURE"] = str(fixture.relative_to(REPO))

    args.db_path.parent.mkdir(parents=True, exist_ok=True)
    store = GraphStore(db_path=args.db_path)
    cache = GuidanceCache(store)

    t0 = time.perf_counter()
    store.seed(build_g0(), val_score=0.0, reset=True, reset_history=True)
    sync_acme_tasks(store.db, fixture=fixture)

    if args.reset_only:
        print(f"reset classroom demo DB at {args.db_path} (graph v0, {len(_load_tasks())} tasks)")
        return 0

    before = _run_task_ids(store, cache, list(SHOWCASE_TASKS), round_id=0)
    before_mean = mean_score(
        [t for t in before if t["task_id"].startswith("classroom-show-refund")]
    )

    def run_split(split: str, graph: Graph, **kwargs: Any):
        traces = []
        for t in _load_tasks(split):
            tr = _run_episode(
                store, cache, t, round_id=kwargs.get("round_id", 1), graph=graph
            )
            traces.append(tr)
        return traces

    round1 = run_round(
        store=store,
        refiner=DeterministicRefiner(),
        run_split=run_split,
        model=RuleBasedModel(),
        cache=cache,
        round_id=1,
    )

    after_round1 = _run_task_ids(store, cache, list(SHOWCASE_TASKS), round_id=2)
    file_after_round1 = next(t for t in after_round1 if t["task_id"] == FILE_SHOWCASE)

    round2 = run_round(
        store=store,
        refiner=DeterministicRefiner(),
        run_split=run_split,
        model=RuleBasedModel(),
        cache=cache,
        round_id=2,
    )

    after = _run_task_ids(store, cache, list(SHOWCASE_TASKS), round_id=3)
    after_mean = mean_score(
        [t for t in after if t["task_id"].startswith("classroom-show-refund")]
    )
    file_after_round2 = next(t for t in after if t["task_id"] == FILE_SHOWCASE)

    elapsed = time.perf_counter() - t0
    summary = _sql_summary(store)

    manifest = {
        "scenario": (
            "10-task classroom set: refunds fail on G0; evolve round 1 enforces "
            "verify→refund; file retrieval still fails on G1 until round 2 adds "
            "verify→get_file prerequisites."
        ),
        "showcase_tasks": list(SHOWCASE_TASKS),
        "before_showcase": before,
        "after_round1_showcase": after_round1,
        "after_showcase": after,
        "before_refund_mean": before_mean,
        "after_refund_mean": after_mean,
        "file_showcase": {
            "task_id": FILE_SHOWCASE,
            "after_round1": file_after_round1,
            "after_round2": file_after_round2,
        },
        "evolve_round_1": {
            "status": round1.status,
            "version": round1.version,
            "val_score": round1.val_score,
            "test_score": round1.test_score,
        },
        "evolve_round_2": {
            "status": round2.status,
            "version": round2.version,
            "val_score": round2.val_score,
            "test_score": round2.test_score,
        },
        "sqlite": summary,
        "elapsed_seconds": round(elapsed, 1),
        "dashboard_task_ids": {
            "primary_demo": "classroom-show-refund-1",
            "second_refund": "classroom-show-refund-2",
            "delayed_file": "classroom-show-file-1",
            "control_status": "classroom-show-status-1",
        },
    }

    print(json.dumps(manifest, indent=2, default=str))

    if args.json_out:
        args.json_out.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        print(f"wrote {args.json_out}", file=sys.stderr)

    if round1.status != "committed" or round2.status != "committed":
        print("error: evolve round did not commit", file=sys.stderr)
        return 2
    if after_mean <= before_mean:
        print("error: showcase refund mean did not improve", file=sys.stderr)
        return 3
    if file_after_round1["score"] > 0:
        print("error: file showcase should still fail after evolve round 1", file=sys.stderr)
        return 4
    if file_after_round2["score"] <= 0:
        print("error: file showcase should pass after evolve round 2", file=sys.stderr)
        return 5
    if elapsed > 120:
        print(f"warning: demo took {elapsed:.1f}s (>120s target)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())