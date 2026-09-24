"""Refiner JSON parse, apply, and structural validation (Task 5 / PLAN §11)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from graph.schema import Graph, Node
from graph.seed import build_g0
from harness.llm import ModelResponse
from harness.refiner import (
    MAX_NEW_NODES_PER_ROUND,
    REFINER_SYSTEM_PROMPT,
    apply_edits,
    parse_refiner_output,
    propose_edits,
    structurally_valid,
)


def test_refiner_system_prompt_is_locked() -> None:
    assert REFINER_SYSTEM_PROMPT == (
        "You edit a procedural graph. Compare successful vs failed traces. "
        "Propose a small JSON edit set. Do not repeat rejected_edits. "
        "Prefer adding a verification node/edge over deleting capability. "
        "Mark `enforced: true` only for safety/policy prerequisites."
    )


def test_parse_valid_json_returns_edits() -> None:
    raw = json.dumps(
        {
            "edits": [
                {
                    "op": "add_edge",
                    "from": "lookup_order",
                    "relation": "NEEDS",
                    "to": "verify_identity",
                    "condition": "before money",
                    "guidance": "verify first",
                    "pitfalls": "skipping verify",
                    "enforced": True,
                }
            ],
            "rationale": "failures skip verify",
        }
    )
    result = parse_refiner_output(raw)
    assert result.status == "ok"
    assert result.proposal is not None
    assert len(result.proposal.edits) == 1
    assert result.proposal.edits[0]["op"] == "add_edge"
    assert result.proposal.rationale == "failures skip verify"


def test_parse_strips_markdown_fences() -> None:
    inner = {"edits": [{"op": "delete_node", "id": "send_email"}], "rationale": "x"}
    raw = f"```json\n{json.dumps(inner)}\n```"
    result = parse_refiner_output(raw)
    assert result.status == "ok"
    assert result.proposal is not None
    assert result.proposal.edits[0]["id"] == "send_email"


def test_malformed_json_retried_once_then_invalid_without_crash() -> None:
    calls: list[str] = []

    class Flaky:
        def complete(self, messages, tools=None, **kwargs):
            calls.append("x")
            if len(calls) == 1:
                return ModelResponse(content="not-json{{{", tool_calls=[], tokens=1)
            return ModelResponse(content="still-broken", tool_calls=[], tokens=1)

    result = propose_edits(
        build_g0(),
        success_traces=[],
        fail_traces=[],
        rejected_edits=[],
        model=Flaky(),
    )
    assert result.status == "invalid"
    assert result.proposal is None
    assert len(calls) == 2  # exactly one retry


def test_malformed_then_valid_on_retry_succeeds() -> None:
    calls: list[int] = []
    good = json.dumps({"edits": [], "rationale": "noop"})

    class Recover:
        def complete(self, messages, tools=None, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                return ModelResponse(content="{bad", tool_calls=[], tokens=1)
            return ModelResponse(content=good, tool_calls=[], tokens=1)

    result = propose_edits(
        build_g0(),
        success_traces=[],
        fail_traces=[],
        rejected_edits=[],
        model=Recover(),
    )
    assert result.status == "ok"
    assert result.proposal is not None
    assert result.proposal.edits == []
    assert len(calls) == 2


def test_apply_edits_mutates_copy_not_original() -> None:
    g0 = build_g0()
    n_nodes = len(g0.nodes)
    n_edges = len(g0.edges)
    edits = [
        {
            "op": "add_node",
            "id": "check_paid_amount",
            "kind": "reason",
            "label": "Check paid amount",
        },
        {
            "op": "add_edge",
            "from": "lookup_order",
            "relation": "THEN",
            "to": "check_paid_amount",
            "condition": "",
            "guidance": "",
            "pitfalls": "",
            "enforced": False,
        },
    ]
    candidate = apply_edits(g0, edits, version=1)
    assert len(g0.nodes) == n_nodes
    assert len(g0.edges) == n_edges
    assert candidate.version == 1
    assert any(n.id == "check_paid_amount" for n in candidate.nodes)
    assert any(e.to_id == "check_paid_amount" for e in candidate.edges)


def test_apply_delete_node_and_incident_edges() -> None:
    g0 = build_g0()
    candidate = apply_edits(g0, [{"op": "delete_node", "id": "send_email"}], version=1)
    assert all(n.id != "send_email" for n in candidate.nodes)
    assert all(
        e.from_id != "send_email" and e.to_id != "send_email" for e in candidate.edges
    )


def test_apply_delete_and_rewrite_edge() -> None:
    g0 = build_g0()
    deleted = apply_edits(
        g0,
        [{"op": "delete_edge", "from": "Start", "to": "lookup_customer"}],
        version=1,
    )
    assert all(
        not (e.from_id == "Start" and e.to_id == "lookup_customer")
        for e in deleted.edges
    )
    rewritten = apply_edits(
        g0,
        [
            {
                "op": "rewrite_edge",
                "from": "lookup_order",
                "to": "verify_identity",
                "condition": "order found",
                "guidance": "verify next",
                "pitfalls": "skipping verify",
                "enforced": True,
            }
        ],
        version=2,
    )
    edge = next(
        e
        for e in rewritten.edges
        if e.from_id == "lookup_order" and e.to_id == "verify_identity"
    )
    assert edge.enforced is True
    assert edge.condition == "order found"
    assert edge.guidance == "verify next"


def test_structural_rejects_unknown_node_refs() -> None:
    g0 = build_g0()
    bad = apply_edits(
        g0,
        [
            {
                "op": "add_edge",
                "from": "lookup_order",
                "relation": "NEEDS",
                "to": "does_not_exist",
                "enforced": True,
            }
        ],
        version=1,
        validate_structure=False,
    )
    ok, reason = structurally_valid(bad, base=g0)
    assert ok is False
    assert "unknown" in reason.lower() or "does_not_exist" in reason


def test_structural_rejects_self_loop() -> None:
    g0 = build_g0()
    looped = apply_edits(
        g0,
        [
            {
                "op": "add_edge",
                "from": "lookup_order",
                "relation": "THEN",
                "to": "lookup_order",
                "enforced": False,
            }
        ],
        version=1,
        validate_structure=False,
    )
    ok, reason = structurally_valid(looped, base=g0)
    assert ok is False
    assert "self" in reason.lower() or "loop" in reason.lower()


def test_structural_rejects_more_than_max_new_nodes() -> None:
    assert MAX_NEW_NODES_PER_ROUND == 5
    g0 = build_g0()
    edits = [
        {
            "op": "add_node",
            "id": f"extra_{i}",
            "kind": "reason",
            "label": f"Extra {i}",
        }
        for i in range(6)
    ]
    fat = apply_edits(g0, edits, version=1, validate_structure=False)
    ok, reason = structurally_valid(fat, base=g0)
    assert ok is False
    assert "5" in reason or "new node" in reason.lower()


def test_structural_requires_path_from_start_to_finish() -> None:
    nodes = [
        Node(id="Start", kind="status", label="Start"),
        Node(id="finish", kind="tool", label="Finish", tool_name="finish"),
        Node(id="orphan", kind="tool", label="Orphan", tool_name="add_note"),
    ]
    # No path Start → finish
    disconnected = Graph(version=1, nodes=nodes, edges=[])
    ok, reason = structurally_valid(disconnected, base=None)
    assert ok is False
    assert "path" in reason.lower() or "finish" in reason.lower()


def test_g0_is_structurally_valid() -> None:
    ok, reason = structurally_valid(build_g0(), base=None)
    assert ok is True, reason


def test_propose_edits_accepts_dict_content_from_model() -> None:
    class DictModel:
        def complete(self, messages, tools=None, **kwargs):
            return ModelResponse(
                content=json.dumps({"edits": [], "rationale": "ok"}),
                tool_calls=[],
                tokens=2,
            )

    result = propose_edits(
        build_g0(),
        success_traces=[],
        fail_traces=[],
        rejected_edits=[],
        model=DictModel(),
    )
    assert result.status == "ok"
    assert result.proposal is not None
    assert result.proposal.edits == []
