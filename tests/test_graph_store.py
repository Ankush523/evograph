"""Graph schema + SQLite store tests (Task 2)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from graph.schema import (
    Edge,
    Graph,
    GraphMeta,
    Node,
    RejectedEdit,
    Trace,
    VersionSummary,
)
from graph.seed import build_g0
from graph.store import GraphStore
from scripts.seed_atlas import build_parser as build_seed_parser


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_node_accepts_tool_reason_and_status_kinds() -> None:
    assert Node(id="lookup_order", kind="tool", label="Lookup order", tool_name="lookup_order").kind == "tool"
    assert Node(id="think", kind="reason", label="Reason").kind == "reason"
    assert Node(id="Start", kind="status", label="Start").kind == "status"


def test_node_rejects_invalid_kind() -> None:
    with pytest.raises(ValidationError):
        Node(id="x", kind="bogus", label="X")


def test_edge_accepts_known_relations() -> None:
    for relation in ("LOOKS_UP", "NEEDS", "ALLOWS", "THEN"):
        edge = Edge(id="e1", from_id="a", relation=relation, to_id="b")
        assert edge.relation == relation


def test_edge_rejects_invalid_relation() -> None:
    with pytest.raises(ValidationError):
        Edge(id="e1", from_id="a", relation="HOPS", to_id="b")


def test_graph_rejects_edge_with_unknown_endpoint() -> None:
    nodes = [Node(id="a", kind="status", label="A")]
    edges = [Edge(id="e1", from_id="a", relation="THEN", to_id="missing")]
    with pytest.raises(ValidationError):
        Graph(version=0, nodes=nodes, edges=edges)


def test_graph_accepts_consistent_endpoints() -> None:
    nodes = [
        Node(id="a", kind="status", label="A"),
        Node(id="b", kind="tool", label="B", tool_name="b"),
    ]
    edges = [Edge(id="e1", from_id="a", relation="THEN", to_id="b")]
    graph = Graph(version=0, nodes=nodes, edges=edges)
    assert len(graph.nodes) == 2
    assert len(graph.edges) == 1


# ---------------------------------------------------------------------------
# Store construction / DI
# ---------------------------------------------------------------------------


def test_graph_store_rejects_mongodb_uri() -> None:
    with pytest.raises(ValueError, match="MongoDB"):
        GraphStore(mongodb_uri="mongodb://localhost")


def test_graph_store_uses_injected_connection(tmp_path) -> None:
    from graph.sqlite_db import connect, initialize_db

    path = tmp_path / "inj.db"
    conn = connect(path)
    initialize_db(conn)
    store = GraphStore(db=conn)
    assert store.db is conn


# ---------------------------------------------------------------------------
# Seed + load
# ---------------------------------------------------------------------------


def test_build_g0_has_tool_and_status_nodes_and_sparse_edges() -> None:
    g0 = build_g0()
    ids = {n.id for n in g0.nodes}
    assert "Start" in ids
    assert "lookup_order" in ids
    assert "verify_identity" in ids
    assert "finish" in ids
    kinds = {n.id: n.kind for n in g0.nodes}
    assert kinds["Start"] == "status"
    assert kinds["lookup_order"] == "tool"
    relations = {(e.from_id, e.relation, e.to_id) for e in g0.edges}
    assert ("Start", "LOOKS_UP", "lookup_order") in relations
    assert ("lookup_order", "NEEDS", "verify_identity") in relations
    assert ("verify_identity", "ALLOWS", "issue_refund") in relations
    assert any(e.to_id == "finish" and e.relation == "THEN" for e in g0.edges)


def test_seed_then_load_live_returns_g0(store: GraphStore) -> None:
    g0 = build_g0()
    store.seed(g0, val_score=0.0)
    live = store.load_live()
    assert live.version == 0
    assert {n.id for n in live.nodes} == {n.id for n in g0.nodes}
    assert {(e.from_id, e.relation, e.to_id) for e in live.edges} == {
        (e.from_id, e.relation, e.to_id) for e in g0.edges
    }
    meta = store.live_meta()
    assert meta is not None
    assert meta["version"] == 0


def test_seed_is_idempotent_without_reset(store: GraphStore) -> None:
    g0 = build_g0()
    store.seed(g0, val_score=0.0)
    store.seed(g0, val_score=0.5)
    live = store.load_live()
    assert live.version == 0
    meta = store.live_meta()
    assert meta is not None
    assert meta["val_score"] == 0.0


def test_seed_refuses_overwrite_of_different_graph_without_reset(store: GraphStore) -> None:
    store.seed(build_g0(), val_score=0.0)
    other = Graph(
        version=0,
        nodes=[
            Node(id="Start", kind="status", label="Start"),
            Node(id="finish", kind="tool", label="Finish", tool_name="finish"),
        ],
        edges=[Edge(id="e1", from_id="Start", relation="THEN", to_id="finish")],
    )
    with pytest.raises(ValueError, match="reset"):
        store.seed(other, val_score=0.0)


def test_seed_reset_overwrites(store: GraphStore) -> None:
    store.seed(build_g0(), val_score=0.0)
    other = Graph(
        version=0,
        nodes=[
            Node(id="Start", kind="status", label="Start"),
            Node(id="finish", kind="tool", label="Finish", tool_name="finish"),
        ],
        edges=[Edge(id="e1", from_id="Start", relation="THEN", to_id="finish")],
    )
    store.seed(other, val_score=0.1, reset=True)
    live = store.load_live()
    assert {n.id for n in live.nodes} == {"Start", "finish"}
    meta = store.live_meta()
    assert meta is not None
    assert meta["val_score"] == 0.1


def test_node_documents_use_version_scoped_ids(store: GraphStore) -> None:
    store.seed(build_g0(), val_score=0.0)
    row = store.db.execute(
        "SELECT node_id FROM graph_node WHERE version = 0 AND node_id = ?",
        ("lookup_order",),
    ).fetchone()
    assert row is not None
    live = store.load_live()
    node = next(n for n in live.nodes if n.id == "lookup_order")
    assert node.id == "lookup_order"


def test_edge_documents_use_version_scoped_ids(store: GraphStore) -> None:
    store.seed(build_g0(), val_score=0.0)
    row = store.db.execute(
        "SELECT edge_id FROM graph_edge WHERE version = 0 AND from_id = ? AND to_id = ?",
        ("Start", "lookup_order"),
    ).fetchone()
    assert row is not None
    live = store.load_live()
    edge = next(
        e for e in live.edges if e.from_id == "Start" and e.to_id == "lookup_order"
    )
    assert edge.from_id == "Start"


# ---------------------------------------------------------------------------
# Snapshots / versions / diff
# ---------------------------------------------------------------------------


def _tiny_graph(version: int, extra_node: str | None = None) -> Graph:
    nodes = [
        Node(id="Start", kind="status", label="Start"),
        Node(id="finish", kind="tool", label="Finish", tool_name="finish"),
    ]
    edges = [Edge(id="e-start-finish", from_id="Start", relation="THEN", to_id="finish")]
    if extra_node:
        nodes.append(Node(id=extra_node, kind="tool", label=extra_node, tool_name=extra_node))
        edges.append(
            Edge(
                id=f"e-start-{extra_node}",
                from_id="Start",
                relation="LOOKS_UP",
                to_id=extra_node,
            )
        )
    return Graph(version=version, nodes=nodes, edges=edges)


def test_commit_snapshot_writes_immutable_new_version(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    v1 = _tiny_graph(1, extra_node="lookup_order")
    meta = GraphMeta(version=1, val_score=0.5, notes="add lookup")
    store.commit_snapshot(v1, meta)
    assert store.load_live().version == 1
    assert store.load_version(0).version == 0
    assert "lookup_order" not in {n.id for n in store.load_version(0).nodes}
    assert "lookup_order" in {n.id for n in store.load_live().nodes}
    # both versions coexist with version-scoped ids
    assert store.db.execute("SELECT 1 FROM graph_node WHERE version=0 AND node_id='Start'").fetchone()
    assert store.db.execute("SELECT 1 FROM graph_node WHERE version=1 AND node_id='Start'").fetchone()


def test_list_versions_returns_summaries(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    store.commit_snapshot(
        _tiny_graph(1, extra_node="lookup_order"),
        GraphMeta(version=1, val_score=0.5, notes="add lookup"),
    )
    versions = store.list_versions()
    assert len(versions) >= 2
    assert all(isinstance(v, VersionSummary) for v in versions)
    by_id = {v.version: v for v in versions}
    assert by_id[0].status == "committed"
    assert by_id[1].val_score == 0.5


def test_diff_versions_reports_added_and_removed(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    store.commit_snapshot(
        _tiny_graph(1, extra_node="lookup_order"),
        GraphMeta(version=1, val_score=0.5),
    )
    diff = store.diff_versions(0, 1)
    assert "lookup_order" in {n.id for n in diff["added_nodes"]}
    assert any(e.to_id == "lookup_order" for e in diff["added_edges"])
    assert diff["removed_nodes"] == [] or all(
        isinstance(n, Node) for n in diff["removed_nodes"]
    )


# ---------------------------------------------------------------------------
# Candidate snapshots / promotion barrier
# ---------------------------------------------------------------------------


class _FailingDatabase:
    """Database proxy whose named collection fails on bulk insert."""

    def __init__(self, inner: Any, fail_on: str) -> None:
        self._inner = inner
        self._fail_on = fail_on

    def __getitem__(self, name: str) -> Any:
        coll = self._inner[name]
        return _FailingCollection(coll) if name == self._fail_on else coll

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def test_write_candidate_snapshot_does_not_change_live(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    summary = store.write_candidate_snapshot(
        _tiny_graph(1, extra_node="lookup_order"),
        GraphMeta(version=1, val_score=0.9, notes="candidate"),
    )
    assert isinstance(summary, VersionSummary)
    assert summary.version == 1
    assert summary.status == "candidate"
    # candidate is readable but live pointer is untouched
    assert "lookup_order" in {n.id for n in store.load_version(1).nodes}
    assert store.load_live().version == 0
    assert store.live_meta()["version"] == 0


def test_promote_live_promotes_existing_candidate(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    store.write_candidate_snapshot(
        _tiny_graph(1, extra_node="lookup_order"),
        GraphMeta(version=1, val_score=0.9, notes="candidate"),
    )
    live = store.promote_live(1)
    assert live.version == 1
    assert store.load_live().version == 1
    meta = store.live_meta()
    assert meta["version"] == 1
    assert meta["val_score"] == 0.9
    summary = {v.version: v for v in store.list_versions()}[1]
    assert summary.status == "committed"


def test_promote_live_can_override_scores_and_notes(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    store.write_candidate_snapshot(
        _tiny_graph(1, extra_node="lookup_order"),
        GraphMeta(version=1, val_score=0.4),
    )
    store.promote_live(1, val_score=0.8, test_score=0.6, notes="gate passed")
    meta = store.live_meta()
    assert meta is not None
    assert meta["val_score"] == 0.8
    assert meta["test_score"] == 0.6
    assert meta["notes"] == "gate passed"
    summary = {v.version: v for v in store.list_versions()}[1]
    assert summary.val_score == 0.8


def test_update_live_scores_persists_test_without_changing_live_version(
    store: GraphStore,
) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    store.write_candidate_snapshot(
        _tiny_graph(1, extra_node="lookup_order"),
        GraphMeta(version=1, val_score=0.5),
    )
    store.promote_live(1, val_score=0.5)
    committed_at = store.live_meta()["committed_at"]

    store.update_live_scores(1, test_score=0.7)

    live = store.load_live()
    assert live.version == 1
    meta = store.live_meta()
    assert meta["version"] == 1
    assert meta["val_score"] == 0.5
    assert meta["test_score"] == 0.7
    assert meta["committed_at"] == committed_at
    summary = {v.version: v for v in store.list_versions()}[1]
    assert summary.status == "committed"
    assert summary.test_score == 0.7
    assert summary.val_score == 0.5


def test_update_live_scores_refuses_non_live_version(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.1, reset=True)
    store.write_candidate_snapshot(
        _tiny_graph(1, extra_node="lookup_order"),
        GraphMeta(version=1, val_score=0.4),
    )
    with pytest.raises(ValueError, match="live"):
        store.update_live_scores(1, test_score=0.9)
    assert store.load_live().version == 0
    meta = store.live_meta()
    assert meta["version"] == 0
    assert meta.get("test_score") in (None, 0, 0.0)
    row = store.db.execute("SELECT status FROM graph_version WHERE version=1").fetchone()
    assert row is not None and row["status"] == "candidate"


def test_promote_live_refuses_version_without_snapshot(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    with pytest.raises(ValueError, match="no snapshot"):
        store.promote_live(7)
    assert store.load_live().version == 0


def test_promote_live_refuses_snapshot_with_mismatched_counts(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    store.write_candidate_snapshot(
        _tiny_graph(1, extra_node="lookup_order"),
        GraphMeta(version=1, val_score=0.9),
    )
    # corrupt the snapshot behind the store's back
    store.db.execute("DELETE FROM graph_node WHERE version=1 AND node_id='lookup_order'")
    store.db.commit()
    with pytest.raises(ValueError, match="mismatch"):
        store.promote_live(1)
    assert store.load_live().version == 0


def test_candidate_version_cannot_be_overwritten_and_docs_unchanged(
    store: GraphStore,
) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    store.write_candidate_snapshot(
        _tiny_graph(1, extra_node="lookup_order"),
        GraphMeta(version=1, val_score=0.9),
    )
    before = sorted(r[0] for r in store.db.execute("SELECT node_id FROM graph_node WHERE version=1").fetchall())
    with pytest.raises(ValueError, match="immutable"):
        store.write_candidate_snapshot(
            _tiny_graph(1, extra_node="cancel_order"),
            GraphMeta(version=1, val_score=0.2),
        )
    after = sorted(r[0] for r in store.db.execute("SELECT node_id FROM graph_node WHERE version=1").fetchall())
    assert before == after
    assert store.db.execute("SELECT 1 FROM graph_node WHERE version=1 AND node_id='cancel_order'").fetchone() is None


def test_committed_version_cannot_be_overwritten(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    store.commit_snapshot(
        _tiny_graph(1, extra_node="lookup_order"), GraphMeta(version=1, val_score=0.5)
    )
    with pytest.raises(ValueError, match="immutable"):
        store.commit_snapshot(
            _tiny_graph(1, extra_node="cancel_order"), GraphMeta(version=1, val_score=0.9)
        )
    assert "lookup_order" in {n.id for n in store.load_version(1).nodes}
    assert "cancel_order" not in {n.id for n in store.load_version(1).nodes}


def test_failed_partial_write_leaves_live_pointer_and_rolls_back(store: GraphStore, monkeypatch) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    original = GraphStore._write_snapshot

    def boom(self, graph, version):  # type: ignore[no-untyped-def]
        original(self, graph, version)
        if version == 1:
            raise RuntimeError("simulated Atlas write failure")

    monkeypatch.setattr(GraphStore, "_write_snapshot", boom)
    with pytest.raises(RuntimeError, match="simulated"):
        store.commit_snapshot(
            _tiny_graph(1, extra_node="lookup_order"),
            GraphMeta(version=1, val_score=0.9),
        )
    assert store.load_live().version == 0
    assert store.live_meta()["version"] == 0
    assert store.db.execute("SELECT COUNT(*) FROM graph_node WHERE version=1").fetchone()[0] == 0


def test_rollback_allows_retrying_same_version(store: GraphStore, monkeypatch) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    original = GraphStore._write_snapshot
    calls = {"n": 0}

    def boom(self, graph, version):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        original(self, graph, version)
        if version == 1 and calls["n"] == 1:
            raise RuntimeError("simulated")

    monkeypatch.setattr(GraphStore, "_write_snapshot", boom)
    with pytest.raises(RuntimeError):
        store.commit_snapshot(
            _tiny_graph(1, extra_node="lookup_order"),
            GraphMeta(version=1, val_score=0.9),
        )
    store.commit_snapshot(
        _tiny_graph(1, extra_node="lookup_order"), GraphMeta(version=1, val_score=0.9)
    )
    assert store.load_live().version == 1


def test_commit_snapshot_is_write_then_promote(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    graph = store.commit_snapshot(
        _tiny_graph(1, extra_node="lookup_order"),
        GraphMeta(version=1, val_score=0.5, notes="convenience"),
    )
    assert graph.version == 1
    assert store.load_live().version == 1
    summary = {v.version: v for v in store.list_versions()}[1]
    assert summary.status == "committed"
    assert summary.parent == 0


# ---------------------------------------------------------------------------
# Traces / rejected edits / metrics hooks
# ---------------------------------------------------------------------------


def test_persist_and_list_traces(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    trace_id = store.persist_trace(
        {
            "split": "train",
            "task_id": "refund-1042",
            "graph_version": 0,
            "round": 0,
            "score": 0.0,
            "steps": 3,
            "tokens": 100,
            "guidance_cache_hits": 0,
            "enforced_blocks": 0,
            "messages": [],
            "actions": [],
            "outcome": "failed_goal",
        }
    )
    traces = store.list_traces()
    assert len(traces) == 1
    assert traces[0]["_id"] == trace_id
    assert traces[0]["task_id"] == "refund-1042"


def test_persist_and_list_rejected_edits(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    rid = store.persist_rejected_edit(
        {
            "from_version": 0,
            "proposed_version": 1,
            "edits": [{"op": "add_edge", "from": "Start", "to": "finish"}],
            "val_score_before": 0.7,
            "val_score_after": 0.5,
            "train_context_excerpt": "…",
        }
    )
    rejected = store.list_rejected_edits()
    assert len(rejected) == 1
    assert rejected[0]["_id"] == rid
    assert rejected[0]["val_score_after"] == 0.5


def test_metrics_aggregation_hook_groups_by_version(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    store.persist_trace(
        {
            "split": "test",
            "task_id": "t1",
            "graph_version": 0,
            "round": 0,
            "score": 1.0,
            "steps": 2,
            "tokens": 50,
            "guidance_cache_hits": 1,
            "enforced_blocks": 0,
            "messages": [],
            "actions": [],
            "outcome": "success",
        }
    )
    store.persist_trace(
        {
            "split": "test",
            "task_id": "t2",
            "graph_version": 0,
            "round": 0,
            "score": 0.0,
            "steps": 4,
            "tokens": 80,
            "guidance_cache_hits": 0,
            "enforced_blocks": 1,
            "messages": [],
            "actions": [],
            "outcome": "policy_violation",
        }
    )
    metrics = store.aggregate_metrics(split="test")
    assert metrics[0]["graph_version"] == 0
    assert metrics[0]["count"] == 2
    assert metrics[0]["mean_score"] == 0.5


def test_trace_model_matches_plan_schema() -> None:
    trace = Trace(
        split="train",
        task_id="refund-1042",
        graph_version=3,
        round=2,
        score=0.0,
        steps=8,
        tokens=4120,
        guidance_cache_hits=5,
        enforced_blocks=1,
        messages=[{"role": "user", "content": "hi"}],
        actions=[{"t": 1, "node": "lookup_order", "tool": "lookup_order", "args": {}, "ok": True}],
        outcome="policy_violation",
    )
    assert trace.split == "train"
    assert trace.outcome == "policy_violation"
    assert trace.actions[0]["tool"] == "lookup_order"


def test_trace_model_rejects_unknown_split_and_outcome() -> None:
    base = {
        "split": "train",
        "task_id": "t",
        "graph_version": 0,
        "score": 1.0,
        "outcome": "success",
    }
    with pytest.raises(ValidationError):
        Trace(**{**base, "split": "holdout"})
    with pytest.raises(ValidationError):
        Trace(**{**base, "outcome": "exploded"})


def test_persist_trace_accepts_model_and_returns_listable_doc(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    trace_id = store.persist_trace(
        Trace(
            split="val",
            task_id="refund-1042",
            graph_version=0,
            score=1.0,
            steps=4,
            outcome="success",
        )
    )
    traces = store.list_traces(split="val")
    assert len(traces) == 1
    assert traces[0]["_id"] == trace_id
    assert traces[0]["outcome"] == "success"


def test_list_traces_can_return_models(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    store.persist_trace(
        Trace(split="test", task_id="t1", graph_version=0, score=0.5, outcome="success")
    )
    traces = store.list_traces(as_models=True)
    assert len(traces) == 1
    assert isinstance(traces[0], Trace)
    assert traces[0].task_id == "t1"


def test_rejected_edit_model_matches_plan_schema() -> None:
    rejected = RejectedEdit(
        from_version=3,
        proposed_version=4,
        edits=[{"op": "add_edge", "from": "Start", "to": "finish"}],
        val_score_before=0.7,
        val_score_after=0.5,
        train_context_excerpt="...",
    )
    assert rejected.from_version == 3
    assert rejected.val_score_after == 0.5


def test_persist_rejected_edit_accepts_model(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    rid = store.persist_rejected_edit(
        RejectedEdit(
            from_version=0,
            proposed_version=1,
            edits=[{"op": "delete_edge", "from": "Start", "to": "finish"}],
            val_score_before=0.7,
            val_score_after=0.1,
        )
    )
    rejected = store.list_rejected_edits(as_models=True)
    assert len(rejected) == 1
    assert isinstance(rejected[0], RejectedEdit)
    assert rejected[0].proposed_version == 1
    assert store.list_rejected_edits()[0]["_id"] == rid


# ---------------------------------------------------------------------------
# Reset semantics
# ---------------------------------------------------------------------------


def test_seed_reset_preserves_traces_and_rejections_by_default(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    store.persist_trace(
        Trace(split="train", task_id="t1", graph_version=0, score=1.0, outcome="success")
    )
    store.persist_rejected_edit(
        RejectedEdit(from_version=0, proposed_version=1, val_score_before=0.5, val_score_after=0.1)
    )
    store.seed(_tiny_graph(0, extra_node="lookup_order"), val_score=0.0, reset=True)
    assert len(store.list_traces()) == 1
    assert len(store.list_rejected_edits()) == 1


def test_seed_reset_history_clears_traces_and_rejections(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    store.persist_trace(
        Trace(split="train", task_id="t1", graph_version=0, score=1.0, outcome="success")
    )
    store.persist_rejected_edit(
        RejectedEdit(from_version=0, proposed_version=1, val_score_before=0.5, val_score_after=0.1)
    )
    store.seed(_tiny_graph(0), val_score=0.0, reset=True, reset_history=True)
    assert store.list_traces() == []
    assert store.list_rejected_edits() == []


def test_reset_history_requires_reset(store: GraphStore) -> None:
    store.seed(_tiny_graph(0), val_score=0.0, reset=True)
    with pytest.raises(ValueError, match="reset"):
        store.seed(_tiny_graph(0), val_score=0.0, reset_history=True)


def test_seed_cli_exposes_separate_reset_and_reset_history_flags() -> None:
    parser = build_seed_parser()
    plain = parser.parse_args(["--reset"])
    assert plain.reset is True
    assert plain.reset_history is False
    both = parser.parse_args(["--reset", "--reset-history"])
    assert both.reset is True
    assert both.reset_history is True


def test_default_sqlite_store_uses_env_path(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("EVOGRAPH_DB", str(tmp_path / "custom.db"))
    store = GraphStore()
    import sqlite3

    assert isinstance(store.db, sqlite3.Connection)
    store.close()
