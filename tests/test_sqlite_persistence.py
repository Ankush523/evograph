"""SQLite persistence layer (executions + evolve rounds)."""

from __future__ import annotations

import sqlite3

import pytest

from graph.cache import GuidanceCache
from graph.schema import Trace
from graph.seed import build_g0
from graph.sqlite_db import transaction
from graph.store import GraphStore
from harness.evolve import run_round
from harness.llm import RuleBasedModel
from harness.refiner import DeterministicRefiner


def _tiny_run_split(split: str, graph, **_kwargs):  # type: ignore[no-untyped-def]
  del graph
  score = 0.8 if split == "val" else 0.6
  return [
    Trace(split=split, task_id="t1", graph_version=0, score=score, outcome="success")
  ]


def test_persist_evolve_round_row(store: GraphStore) -> None:
    store.seed(build_g0(), reset=True, reset_history=True)
    rid = store.persist_evolve_round(
        round_number=1,
        parent_version=0,
        candidate_version=None,
        status="invalid",
        val_score=None,
        test_score=None,
        train_score=0.5,
        rationale="",
        error="empty",
    )
    row = store.db.execute(
        "SELECT * FROM evolve_round WHERE round_id = ?", (rid,)
    ).fetchone()
    assert row is not None
    assert row["status"] == "invalid"
    assert not store.db.in_transaction
    with sqlite3.connect(store.db_path) as other:
        assert other.execute(
            "SELECT status FROM evolve_round WHERE round_id = ?", (rid,)
        ).fetchone() == ("invalid",)

    # No guidance-cache write or manual commit may rescue the next transaction.
    store.persist_trace(
        Trace(split="train", task_id="t1", graph_version=0, score=0.0, outcome="failed_goal")
    )
    assert not store.db.in_transaction


@pytest.mark.parametrize("rollback", [False, True])
def test_evolve_round_joins_outer_transaction(store: GraphStore, rollback: bool) -> None:
    store.seed(build_g0(), reset=True, reset_history=True)

    def write_round() -> None:
        with transaction(store.db):
            store.persist_evolve_round(
                round_number=1,
                parent_version=0,
                candidate_version=None,
                status="invalid",
                val_score=None,
                test_score=None,
                train_score=0.0,
                rationale="",
                error="empty",
            )
            assert store.db.in_transaction
            with sqlite3.connect(store.db_path) as other:
                assert other.execute("SELECT COUNT(*) FROM evolve_round").fetchone()[0] == 0
            if rollback:
                raise RuntimeError("abort outer transaction")

    if rollback:
        with pytest.raises(RuntimeError, match="abort outer transaction"):
            write_round()
    else:
        write_round()
    assert not store.db.in_transaction
    with sqlite3.connect(store.db_path) as other:
        assert other.execute("SELECT COUNT(*) FROM evolve_round").fetchone()[0] == (0 if rollback else 1)


def test_guidance_cache_write_commits_before_persist_trace(store: GraphStore) -> None:
    """Guidance cache writes must not leave an open transaction (executions never commit)."""
    store.seed(build_g0(), reset=True, reset_history=True)
    cache = GuidanceCache(store)
    cache.set(0, "Start", "query-hash-1", "verify before refund")
    assert not store.db.in_transaction

    store.persist_trace(
        Trace(
            split="train",
            task_id="t1",
            graph_version=0,
            score=0.0,
            outcome="policy_violation",
        )
    )
    assert not store.db.in_transaction

    path = store.db_path
    assert path is not None
    other = sqlite3.connect(str(path))
    try:
        count = other.execute("SELECT COUNT(*) FROM execution").fetchone()[0]
    finally:
        other.close()
    assert count == 1


def test_run_round_writes_evolve_round(store: GraphStore) -> None:
    store.seed(build_g0(), val_score=0.1, reset=True, reset_history=True)
    run_round(
        store=store,
        refiner=DeterministicRefiner(),
        run_split=_tiny_run_split,
        model=RuleBasedModel(),
        round_id=1,
    )
    count = store.db.execute("SELECT COUNT(*) FROM evolve_round").fetchone()[0]
    assert count >= 1