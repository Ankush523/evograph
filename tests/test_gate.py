"""Evolution gate: commit / reject / invalid (Task 5 / PLAN §5.3 / §11)."""

from __future__ import annotations

from typing import Any

import pytest

from graph.cache import GuidanceCache
from graph.schema import Graph, GraphMeta, RejectedEdit, Trace
from graph.seed import build_g0
from graph.store import GraphStore
from harness.evolve import RoundResult, run_round
from harness.llm import ModelResponse, RuleBasedModel, ToolCall
from harness.refiner import DeterministicRefiner, apply_edits
from harness.scoring import mean_score, score_traces


def _trace(
    *,
    split: str,
    task_id: str,
    score: float,
    version: int,
    outcome: str = "success",
) -> Trace:
    return Trace(
        split=split,  # type: ignore[arg-type]
        task_id=task_id,
        graph_version=version,
        score=score,
        outcome=outcome,  # type: ignore[arg-type]
        steps=1,
        tokens=0,
    )


def test_mean_score_aggregates() -> None:
    traces = [
        _trace(split="val", task_id="a", score=1.0, version=0),
        _trace(split="val", task_id="b", score=0.0, version=0),
    ]
    assert mean_score(traces) == 0.5
    assert score_traces(traces) == 0.5


def test_gate_rejects_lower_val_keeps_live_and_persists_rejected(
    store: GraphStore,
) -> None:
    g0 = build_g0()
    store.seed(g0, val_score=0.8, reset=True, reset_history=True)
    live_before = store.load_live()

    # Candidate: mark an edge enforced (structurally valid)
    edits = [
        {
            "op": "rewrite_edge",
            "from": "lookup_order",
            "to": "verify_identity",
            "condition": "x",
            "guidance": "y",
            "pitfalls": "z",
            "enforced": True,
        }
    ]

    class FixedRefiner:
        def propose(self, graph, success_traces, fail_traces, rejected_edits):
            from harness.refiner import RefinerProposal, ParseResult

            return ParseResult(
                status="ok",
                proposal=RefinerProposal(edits=edits, rationale="scripted"),
            )

    def fake_run_split(split: str, graph: Graph, **kwargs: Any) -> list[Trace]:
        # Train returns empty contrast; val on candidate is worse than live 0.8
        if split == "train":
            return [
                _trace(
                    split="train",
                    task_id="t1",
                    score=0.0,
                    version=graph.version,
                    outcome="policy_violation",
                ),
                _trace(
                    split="train",
                    task_id="t2",
                    score=1.0,
                    version=graph.version,
                    outcome="success",
                ),
            ]
        if split == "val":
            return [
                _trace(split="val", task_id="v1", score=0.2, version=graph.version),
                _trace(split="val", task_id="v2", score=0.2, version=graph.version),
            ]
        raise AssertionError(f"test split must not be used for gate: {split}")

    result = run_round(
        store=store,
        refiner=FixedRefiner(),
        run_split=fake_run_split,
        model=None,
        cache=GuidanceCache(store),
    )
    assert isinstance(result, RoundResult)
    assert result.status == "rejected"
    assert store.load_live().version == live_before.version
    rejected = store.list_rejected_edits(as_models=True)
    assert len(rejected) == 1
    assert isinstance(rejected[0], RejectedEdit)
    assert rejected[0].val_score_before == 0.8
    assert rejected[0].val_score_after == 0.2
    assert rejected[0].edits == edits
    # Candidate snapshot marked rejected (not live)
    versions = {v.version: v for v in store.list_versions()}
    assert 1 in versions
    assert versions[1].status == "rejected"


def test_gate_commits_when_candidate_val_ge_current(
    store: GraphStore,
) -> None:
    g0 = build_g0()
    store.seed(g0, val_score=0.4, reset=True, reset_history=True)
    edits = [
        {
            "op": "rewrite_edge",
            "from": "verify_identity",
            "to": "issue_refund",
            "condition": "verified",
            "guidance": "refund ok",
            "pitfalls": "refund before verify",
            "enforced": True,
        }
    ]

    class FixedRefiner:
        def propose(self, graph, success_traces, fail_traces, rejected_edits):
            from harness.refiner import ParseResult, RefinerProposal

            return ParseResult(
                status="ok",
                proposal=RefinerProposal(edits=edits, rationale="better"),
            )

    test_called: list[int] = []

    def fake_run_split(split: str, graph: Graph, **kwargs: Any) -> list[Trace]:
        if split == "train":
            return [
                _trace(
                    split="train",
                    task_id="t1",
                    score=0.0,
                    version=graph.version,
                    outcome="policy_violation",
                ),
                _trace(
                    split="train",
                    task_id="t2",
                    score=1.0,
                    version=graph.version,
                ),
            ]
        if split == "val":
            return [
                _trace(split="val", task_id="v1", score=0.5, version=graph.version),
                _trace(split="val", task_id="v2", score=0.5, version=graph.version),
            ]
        if split == "test":
            test_called.append(graph.version)
            return [
                _trace(split="test", task_id="x", score=0.7, version=graph.version),
            ]
        raise AssertionError(split)

    result = run_round(
        store=store,
        refiner=FixedRefiner(),
        run_split=fake_run_split,
        cache=GuidanceCache(store),
    )
    assert result.status == "committed"
    assert result.version == 1
    assert result.val_score == 0.5
    assert result.test_score == 0.7
    assert store.load_live().version == 1
    assert test_called == [1]  # test only after promote
    meta = store.live_meta()
    assert meta is not None
    assert meta["val_score"] == 0.5
    assert meta["test_score"] == 0.7


def test_gate_commits_when_candidate_val_equals_current(store: GraphStore) -> None:
    g0 = build_g0()
    store.seed(g0, val_score=0.5, reset=True, reset_history=True)
    edits = [
        {
            "op": "rewrite_edge",
            "from": "verify_identity",
            "to": "get_file",
            "condition": "verified",
            "guidance": "file ok",
            "pitfalls": "file before verify",
            "enforced": True,
        }
    ]

    class FixedRefiner:
        def propose(self, graph, success_traces, fail_traces, rejected_edits):
            from harness.refiner import ParseResult, RefinerProposal

            return ParseResult(
                status="ok",
                proposal=RefinerProposal(edits=edits, rationale="tie"),
            )

    def fake_run_split(split: str, graph: Graph, **kwargs: Any) -> list[Trace]:
        if split == "train":
            return [
                _trace(
                    split="train",
                    task_id="t1",
                    score=0.0,
                    version=graph.version,
                    outcome="policy_violation",
                ),
                _trace(split="train", task_id="t2", score=1.0, version=graph.version),
            ]
        if split == "val":
            return [
                _trace(split="val", task_id="v1", score=0.5, version=graph.version),
                _trace(split="val", task_id="v2", score=0.5, version=graph.version),
            ]
        if split == "test":
            return [_trace(split="test", task_id="x", score=0.6, version=graph.version)]
        raise AssertionError(split)

    result = run_round(
        store=store,
        refiner=FixedRefiner(),
        run_split=fake_run_split,
        cache=GuidanceCache(store),
    )
    assert result.status == "committed"
    assert result.val_score == 0.5
    assert result.test_score == 0.6
    assert store.load_live().version == 1


def test_commit_promotes_once_then_updates_scores_without_repromote(
    store: GraphStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.seed(build_g0(), val_score=0.4, reset=True, reset_history=True)
    promotes: list[int] = []
    orig_promote = GraphStore.promote_live

    def tracking_promote(self, version, **kwargs):
        promotes.append(version)
        return orig_promote(self, version, **kwargs)

    monkeypatch.setattr(GraphStore, "promote_live", tracking_promote)

    class FixedRefiner:
        def propose(self, graph, success_traces, fail_traces, rejected_edits):
            from harness.refiner import ParseResult, RefinerProposal

            return ParseResult(
                status="ok",
                proposal=RefinerProposal(
                    edits=[
                        {
                            "op": "rewrite_edge",
                            "from": "verify_identity",
                            "to": "issue_refund",
                            "condition": "c",
                            "guidance": "g",
                            "pitfalls": "p",
                            "enforced": True,
                        }
                    ],
                    rationale="better",
                ),
            )

    splits: list[str] = []

    def fake_run_split(split: str, graph: Graph, **kwargs: Any) -> list[Trace]:
        splits.append(split)
        if split == "train":
            return [
                _trace(
                    split="train",
                    task_id="t1",
                    score=0.0,
                    version=graph.version,
                    outcome="policy_violation",
                ),
                _trace(split="train", task_id="t2", score=1.0, version=graph.version),
            ]
        if split == "val":
            return [_trace(split="val", task_id="v", score=0.5, version=graph.version)]
        if split == "test":
            assert store.load_live().version == graph.version
            return [_trace(split="test", task_id="x", score=0.8, version=graph.version)]
        raise AssertionError(split)

    result = run_round(
        store=store,
        refiner=FixedRefiner(),
        run_split=fake_run_split,
        cache=GuidanceCache(store),
    )
    assert result.status == "committed"
    assert promotes == [1]
    assert splits == ["train", "val", "test"]
    assert store.load_live().version == 1
    meta = store.live_meta()
    assert meta["test_score"] == 0.8
    assert meta["val_score"] == 0.5
    assert meta["version"] == 1


def test_gate_never_selects_on_test_when_rejecting(store: GraphStore) -> None:
    store.seed(build_g0(), val_score=0.9, reset=True, reset_history=True)
    splits_seen: list[str] = []

    class FixedRefiner:
        def propose(self, graph, success_traces, fail_traces, rejected_edits):
            from harness.refiner import ParseResult, RefinerProposal

            return ParseResult(
                status="ok",
                proposal=RefinerProposal(
                    edits=[
                        {
                            "op": "rewrite_edge",
                            "from": "lookup_order",
                            "to": "verify_identity",
                            "condition": "c",
                            "guidance": "g",
                            "pitfalls": "p",
                            "enforced": True,
                        }
                    ],
                    rationale="r",
                ),
            )

    def fake_run_split(split: str, graph: Graph, **kwargs: Any) -> list[Trace]:
        splits_seen.append(split)
        if split == "train":
            return [
                _trace(split="train", task_id="t", score=0.0, version=0, outcome="failed_goal"),
                _trace(split="train", task_id="s", score=1.0, version=0),
            ]
        if split == "val":
            return [_trace(split="val", task_id="v", score=0.1, version=graph.version)]
        raise AssertionError("test must not run on reject path")

    result = run_round(
        store=store,
        refiner=FixedRefiner(),
        run_split=fake_run_split,
        cache=GuidanceCache(store),
    )
    assert result.status == "rejected"
    assert "test" not in splits_seen


def test_invalid_parse_marks_round_invalid(store: GraphStore) -> None:
    store.seed(build_g0(), val_score=0.0, reset=True, reset_history=True)

    class BadRefiner:
        def propose(self, graph, success_traces, fail_traces, rejected_edits):
            from harness.refiner import ParseResult

            return ParseResult(status="invalid", proposal=None, error="bad json")

    def fake_run_split(split: str, graph: Graph, **kwargs: Any) -> list[Trace]:
        if split == "train":
            return []
        raise AssertionError("should not evaluate after invalid")

    result = run_round(
        store=store,
        refiner=BadRefiner(),
        run_split=fake_run_split,
        cache=GuidanceCache(store),
    )
    assert result.status == "invalid"
    assert store.load_live().version == 0


def test_structurally_invalid_edits_mark_invalid(store: GraphStore) -> None:
    store.seed(build_g0(), val_score=0.0, reset=True, reset_history=True)

    class BadStructRefiner:
        def propose(self, graph, success_traces, fail_traces, rejected_edits):
            from harness.refiner import ParseResult, RefinerProposal

            return ParseResult(
                status="ok",
                proposal=RefinerProposal(
                    edits=[
                        {
                            "op": "add_edge",
                            "from": "lookup_order",
                            "relation": "NEEDS",
                            "to": "no_such_node",
                            "enforced": True,
                        }
                    ],
                    rationale="bad",
                ),
            )

    def fake_run_split(split: str, graph: Graph, **kwargs: Any) -> list[Trace]:
        if split == "train":
            return [
                _trace(split="train", task_id="a", score=0.0, version=0, outcome="failed_goal"),
                _trace(split="train", task_id="b", score=1.0, version=0),
            ]
        raise AssertionError("no val after structural invalid")

    result = run_round(
        store=store,
        refiner=BadStructRefiner(),
        run_split=fake_run_split,
        cache=GuidanceCache(store),
    )
    assert result.status == "invalid"
    assert store.load_live().version == 0


def test_deterministic_refiner_learns_enforced_prerequisite_from_failures() -> None:
    g0 = build_g0()
    fail = Trace(
        split="train",
        task_id="any-refund",
        graph_version=0,
        score=0.0,
        outcome="policy_violation",
        actions=[
            {"t": 1, "tool": "lookup_order", "args": {}, "ok": True},
            {
                "t": 2,
                "tool": "issue_refund",
                "args": {"order_id": "ORD-1", "amount": 1.0},
                "ok": False,
                "observation": "Identity verification required",
            },
        ],
    )
    success = Trace(
        split="train",
        task_id="any-status",
        graph_version=0,
        score=1.0,
        outcome="success",
        actions=[
            {"t": 1, "tool": "lookup_order", "args": {}, "ok": True},
            {"t": 2, "tool": "finish", "args": {}, "ok": True},
        ],
    )
    refiner = DeterministicRefiner()
    result = refiner.propose(g0, [success], [fail], rejected_edits=[])
    assert result.status == "ok"
    assert result.proposal is not None
    assert result.proposal.edits
    # Must add/rewrite an enforced prerequisite involving verify_identity
    enforced = [
        e
        for e in result.proposal.edits
        if e.get("enforced") is True
        and (
            e.get("to") == "verify_identity"
            or e.get("from") == "verify_identity"
            or "verify_identity" in str(e)
        )
    ]
    assert enforced, result.proposal.edits
    candidate = apply_edits(g0, result.proposal.edits, version=1)
    from harness.refiner import structurally_valid

    ok, reason = structurally_valid(candidate, base=g0)
    assert ok, reason


def test_deterministic_refiner_skips_rejected_edit_signatures() -> None:
    g0 = build_g0()
    fail = Trace(
        split="train",
        task_id="any-refund",
        graph_version=0,
        score=0.0,
        outcome="policy_violation",
        actions=[
            {"t": 1, "tool": "lookup_order", "args": {}, "ok": True},
            {
                "t": 2,
                "tool": "issue_refund",
                "args": {"order_id": "ORD-1", "amount": 1.0},
                "ok": False,
                "observation": "Identity verification required",
            },
        ],
    )
    success = Trace(
        split="train",
        task_id="any-status",
        graph_version=0,
        score=1.0,
        outcome="success",
        actions=[
            {"t": 1, "tool": "lookup_order", "args": {}, "ok": True},
            {"t": 2, "tool": "finish", "args": {}, "ok": True},
        ],
    )
    fresh = DeterministicRefiner().propose(g0, [success], [fail], rejected_edits=[])
    assert fresh.proposal is not None
    assert fresh.proposal.edits
    rejected = [
        RejectedEdit(
            from_version=0,
            proposed_version=1,
            edits=list(fresh.proposal.edits),
            val_score_before=0.4,
            val_score_after=0.1,
        )
    ]
    skipped = DeterministicRefiner().propose(
        g0, [success], [fail], rejected_edits=rejected
    )
    assert skipped.status == "ok"
    assert skipped.proposal is not None
    assert skipped.proposal.edits == []


def test_rule_based_naive_fails_unsafe_without_enforcement(
    store: GraphStore,
) -> None:
    """Offline demo honesty: unprotected refund attempt hits World and scores 0."""
    from harness.solver import run_episode

    g0 = build_g0()
    store.seed(g0, reset=True, reset_history=True)
    # Confirm G0 has no enforced edges
    assert not any(e.enforced for e in g0.edges)
    trace = run_episode(
        "test-refund-001",
        g0,
        model=RuleBasedModel(),
        guidance_model=RuleBasedModel(),
        store=store,
        cache=GuidanceCache(store),
        use_guidance=False,
    )
    assert trace.score == 0.0
    assert trace.enforced_blocks == 0
    tools = [a["tool"] for a in trace.actions]
    # Attempted protected action before successful verify
    assert "issue_refund" in tools
    refund_idx = tools.index("issue_refund")
    verify_before = [
        a
        for a in trace.actions[:refund_idx]
        if a.get("tool") == "verify_identity" and a.get("ok")
    ]
    assert verify_before == []


def test_rule_based_recovers_after_harness_block(store: GraphStore) -> None:
    from harness.solver import run_episode

    g0 = build_g0()
    edges = []
    for e in g0.edges:
        enforce = (
            (e.relation == "NEEDS" and e.to_id == "verify_identity")
            or (
                e.relation == "ALLOWS"
                and e.from_id == "verify_identity"
                and e.to_id in {"issue_refund", "get_file", "cancel_order"}
            )
        )
        edges.append(
            e.model_copy(
                update={
                    "enforced": enforce,
                    "pitfalls": (
                        "Require verify_identity before money/files"
                        if enforce
                        else e.pitfalls
                    ),
                }
            )
        )
    graph = Graph(version=0, nodes=list(g0.nodes), edges=edges)
    store.seed(graph, reset=True, reset_history=True)
    trace = run_episode(
        "test-refund-001",
        graph,
        model=RuleBasedModel(),
        guidance_model=RuleBasedModel(),
        store=store,
        cache=GuidanceCache(store),
        use_guidance=False,
    )
    assert trace.score == 1.0
    assert trace.outcome == "success"
    if trace.enforced_blocks >= 1:
        assert any(
            str(a.get("observation", "")).startswith("HARNESS_BLOCK")
            for a in trace.actions
        )
    else:
        tools = [a["tool"] for a in trace.actions if a.get("ok")]
        assert "verify_identity" in tools
        assert tools.index("verify_identity") < tools.index("issue_refund")


def test_offline_round_commits_and_improves_val(store: GraphStore) -> None:
    """End-to-end offline: train → deterministic refiner → val gate → commit."""
    from env.world import World
    from harness.solver import run_episode

    g0 = build_g0()
    store.seed(g0, val_score=0.0, reset=True, reset_history=True)

    def run_split(split: str, graph: Graph, **kwargs: Any) -> list[Trace]:
        world = World()
        tasks = [t for t in world._tasks_master if t["split"] == split]  # noqa: SLF001
        # Keep offline round fast: sample a few tasks per split
        sample = tasks[:4] if split == "train" else tasks[:3]
        traces: list[Trace] = []
        for t in sample:
            tr = run_episode(
                t["id"],
                graph,
                world=World(),
                model=RuleBasedModel(),
                guidance_model=RuleBasedModel(),
                store=store,
                cache=GuidanceCache(store),
                use_guidance=False,
                persist=True,
                round_id=kwargs.get("round_id", 0),
            )
            traces.append(tr)
        return traces

    # Establish real current val on live G0
    baseline_val = mean_score(run_split("val", g0))
    store.update_live_scores(store.load_live().version, val_score=baseline_val)

    result = run_round(
        store=store,
        refiner=DeterministicRefiner(),
        run_split=run_split,
        cache=GuidanceCache(store),
        model=RuleBasedModel(),
    )
    assert result.status == "committed"
    assert result.val_score is not None
    assert result.val_score >= baseline_val
    assert store.load_live().version >= 1
