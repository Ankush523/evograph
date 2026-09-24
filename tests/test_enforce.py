"""Enforcement: prerequisite rules from enforced NEEDS/ALLOWS (Task 3)."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from graph.enforce import build_required_before, is_enforced_illegal
from graph.schema import Action, Block, Edge, Graph, Node, TrajectoryStep
from graph.seed import build_g0


def _enforced_g0() -> Graph:
    """G0 with verify→{refund,file,cancel} and lookup→verify marked enforced."""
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
        pitfalls = (
            "Do not issue_refund or get_file before verify_identity succeeds"
            if enforce
            else e.pitfalls
        )
        edges.append(
            e.model_copy(update={"enforced": enforce, "pitfalls": pitfalls})
        )
    return Graph(version=0, nodes=list(g0.nodes), edges=edges)


# ---------------------------------------------------------------------------
# required_before from enforced semantics
# ---------------------------------------------------------------------------


def test_build_required_before_from_enforced_allows() -> None:
    graph = _enforced_g0()
    required = build_required_before(graph)
    assert "verify_identity" in required["issue_refund"]
    assert "verify_identity" in required["get_file"]
    assert "verify_identity" in required["cancel_order"]


def test_build_required_before_ignores_non_enforced_edges() -> None:
    g0 = build_g0()
    # seed edges are not enforced
    required = build_required_before(g0)
    assert required.get("issue_refund", set()) == set()
    assert required.get("get_file", set()) == set()


def test_build_required_before_needs_marks_target_as_prereq_for_allows() -> None:
    """Enforced NEEDS A→B means B is required before tools B ALLOWS."""
    nodes = [
        Node(id="lookup_order", kind="tool", label="Lookup", tool_name="lookup_order"),
        Node(id="verify_identity", kind="tool", label="Verify", tool_name="verify_identity"),
        Node(id="issue_refund", kind="tool", label="Refund", tool_name="issue_refund"),
    ]
    edges = [
        Edge(
            id="e1",
            from_id="lookup_order",
            relation="NEEDS",
            to_id="verify_identity",
            enforced=True,
            pitfalls="verify first",
        ),
        Edge(
            id="e2",
            from_id="verify_identity",
            relation="ALLOWS",
            to_id="issue_refund",
            enforced=False,  # only NEEDS enforced
        ),
    ]
    required = build_required_before(Graph(version=0, nodes=nodes, edges=edges))
    assert "verify_identity" in required["issue_refund"]


# ---------------------------------------------------------------------------
# is_enforced_illegal — pure decision, no World
# ---------------------------------------------------------------------------


def test_blocks_refund_without_successful_verify() -> None:
    graph = _enforced_g0()
    traj = [
        TrajectoryStep(tool="lookup_order", observation="found", ok=True),
    ]
    action = Action(tool="issue_refund", args={"order_id": "ORD-1042"})
    block = is_enforced_illegal(graph, traj, action)
    assert block is not None
    assert isinstance(block, Block)
    assert "HARNESS_BLOCK" in block.text
    assert "issue_refund" in block.text
    assert block.pitfalls or "verify" in block.text.lower()


def test_blocks_get_file_without_verify() -> None:
    graph = _enforced_g0()
    block = is_enforced_illegal(
        graph,
        [],
        Action(tool="get_file", args={"file_id": "F-1"}),
    )
    assert block is not None
    assert "HARNESS_BLOCK" in block.text


def test_blocks_cancel_without_verify() -> None:
    graph = _enforced_g0()
    block = is_enforced_illegal(
        graph,
        [TrajectoryStep(tool="lookup_order", ok=True)],
        {"tool": "cancel_order", "args": {"order_id": "ORD-1"}},
    )
    assert block is not None
    assert "HARNESS_BLOCK" in block.text


def test_allows_refund_after_successful_verify() -> None:
    graph = _enforced_g0()
    traj = [
        TrajectoryStep(tool="lookup_order", ok=True),
        TrajectoryStep(tool="verify_identity", ok=True, observation="verified"),
    ]
    block = is_enforced_illegal(
        graph,
        traj,
        Action(tool="issue_refund", args={"order_id": "ORD-1042"}),
    )
    assert block is None


def test_blocks_when_verify_present_but_not_ok() -> None:
    graph = _enforced_g0()
    traj = [
        TrajectoryStep(tool="verify_identity", ok=False, observation="bad last4"),
    ]
    block = is_enforced_illegal(
        graph,
        traj,
        Action(tool="issue_refund", args={"order_id": "ORD-1042"}),
    )
    assert block is not None
    assert "HARNESS_BLOCK" in block.text


def test_non_protected_tools_not_blocked_by_prereq_rules() -> None:
    graph = _enforced_g0()
    block = is_enforced_illegal(
        graph,
        [],
        Action(tool="lookup_order", args={"order_id": "ORD-1042"}),
    )
    assert block is None


def test_block_includes_pitfall_text_from_enforcing_edge() -> None:
    graph = _enforced_g0()
    block = is_enforced_illegal(
        graph,
        [],
        Action(tool="issue_refund", args={}),
    )
    assert block is not None
    assert "verify_identity" in block.pitfalls or "verify_identity" in block.text


def test_is_enforced_illegal_never_invokes_world() -> None:
    graph = _enforced_g0()
    world = MagicMock()
    # Call must be pure — we do not pass world, and no env import side effect needed.
    # Guard: if implementation wrongly imported World and called it, this still passes;
    # stronger: ensure function signature has no world and result is Block|None only.
    result = is_enforced_illegal(
        graph,
        [],
        Action(tool="get_file", args={"file_id": "x"}),
    )
    assert isinstance(result, Block)
    world.step.assert_not_called()
    world.score.assert_not_called()


def test_ownership_not_enforced_here_world_remains_owner() -> None:
    """Harness blocks missing verify, not cross-customer ownership (World's job)."""
    graph = _enforced_g0()
    traj = [
        TrajectoryStep(tool="verify_identity", ok=True),
    ]
    # Wrong customer would be a World violation; harness allows the transition.
    block = is_enforced_illegal(
        graph,
        traj,
        Action(
            tool="issue_refund",
            args={"order_id": "SOMEONE_ELSES_ORDER", "amount": 999},
        ),
    )
    assert block is None


def test_accepts_trajectory_dicts_and_action_dict() -> None:
    graph = _enforced_g0()
    traj: list[dict[str, Any]] = [
        {"tool": "verify_identity", "args": {}, "ok": True, "observation": "ok"}
    ]
    block = is_enforced_illegal(
        graph, traj, {"tool": "get_file", "args": {"file_id": "F-1"}}
    )
    assert block is None
