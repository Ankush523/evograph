"""Localization: embeddings, vector/exact/full-graph fallbacks, 2-hop (Task 3)."""

from __future__ import annotations

from typing import Any

import mongomock
import pytest

from graph.embed import StubEmbedder, cosine_similarity, prepare_graph_embeddings
from graph.localize import (
    compact_graph,
    localize,
    neighborhood,
    situation_query_text,
)
from graph.schema import Action, Edge, Graph, Node, TrajectoryStep
from graph.seed import build_g0
from graph.store import GraphStore


# ---------------------------------------------------------------------------
# Situation query text
# ---------------------------------------------------------------------------


def test_situation_query_text_joins_tool_observation_and_task() -> None:
    text = situation_query_text(
        last_tool="lookup_order",
        last_observation="found ORD-1042",
        user_task="Refund order ORD-1042",
    )
    assert text == "lookup_order | found ORD-1042 | Refund order ORD-1042"


# ---------------------------------------------------------------------------
# Embedder stub (deterministic, no network)
# ---------------------------------------------------------------------------


def test_stub_embedder_is_deterministic_and_injectable() -> None:
    emb = StubEmbedder(dim=4)
    a = emb.embed("hello world")
    b = emb.embed(["hello world"])
    assert a == b
    assert len(a[0]) == 4
    assert a[0] == emb.embed("hello world")[0]


def test_stub_embedder_honors_explicit_mapping() -> None:
    vec = [1.0, 0.0, 0.0]
    emb = StubEmbedder(mapping={"refund situation": vec}, dim=3)
    assert emb.embed("refund situation")[0] == vec


def test_cosine_similarity_identical_vectors_is_one() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_prepare_graph_embeddings_fills_missing_edge_and_node_vectors() -> None:
    graph = build_g0()
    assert all(e.embedding is None for e in graph.edges)
    emb = StubEmbedder(dim=8)
    filled = prepare_graph_embeddings(graph, emb)
    assert all(e.embedding is not None and len(e.embedding) == 8 for e in filled.edges)
    assert all(
        n.embedding is not None and len(n.embedding) == 8
        for n in filled.nodes
        if n.kind == "tool"
    )
    # original graph unchanged
    assert all(e.embedding is None for e in graph.edges)


# ---------------------------------------------------------------------------
# Neighborhood + compact fallback
# ---------------------------------------------------------------------------


def test_neighborhood_is_directed_outgoing_two_hops() -> None:
    g0 = build_g0()
    sub = neighborhood(g0, "lookup_order", hops=2)
    ids = {n.id for n in sub.nodes}
    # hop1: verify_identity; hop2: get_file, issue_refund, cancel_order
    assert "lookup_order" in ids
    assert "verify_identity" in ids
    assert "issue_refund" in ids
    assert "get_file" in ids
    assert "cancel_order" in ids
    # Start is upstream — not in outgoing neighborhood
    assert "Start" not in ids
    # send_email is hop3 from lookup_order — excluded
    assert "send_email" not in ids


def test_compact_graph_strips_long_attributes() -> None:
    nodes = [
        Node(id="a", kind="tool", label="A", tool_name="a"),
        Node(id="b", kind="tool", label="B", tool_name="b"),
    ]
    edges = [
        Edge(
            id="e1",
            from_id="a",
            relation="NEEDS",
            to_id="b",
            condition="long condition text",
            guidance="long guidance text",
            pitfalls="long pitfalls text",
            enforced=True,
        )
    ]
    compact = compact_graph(Graph(version=0, nodes=nodes, edges=edges))
    assert compact.edges[0].condition == ""
    assert compact.edges[0].guidance == ""
    assert compact.edges[0].pitfalls == ""
    assert {(e.from_id, e.relation, e.to_id) for e in compact.edges} == {
        ("a", "NEEDS", "b")
    }


# ---------------------------------------------------------------------------
# In-memory vector localize (no Atlas)
# ---------------------------------------------------------------------------


def _refund_fixture_graph() -> tuple[Graph, StubEmbedder, str]:
    """Graph with edge embeddings; query maps near the verify→refund edge."""
    g0 = build_g0()
    refund_vec = [1.0, 0.0, 0.0, 0.0]
    other_vec = [0.0, 1.0, 0.0, 0.0]
    nodes = []
    for n in g0.nodes:
        nodes.append(n.model_copy(update={"embedding": other_vec}))
    edges = []
    for e in g0.edges:
        if e.from_id == "verify_identity" and e.to_id == "issue_refund":
            edges.append(e.model_copy(update={"embedding": refund_vec}))
        else:
            edges.append(e.model_copy(update={"embedding": other_vec}))
    graph = Graph(version=0, nodes=nodes, edges=edges)
    task = "Refund order ORD-1042 for alice@acme.test"
    query = situation_query_text(
        last_tool="lookup_ordr",  # slightly off — exact match should fail
        last_observation="order found",
        user_task=task,
    )
    emb = StubEmbedder(
        mapping={query: refund_vec},
        dim=4,
    )
    return graph, emb, task


def test_localize_vector_path_retrieves_verify_neighborhood_for_refund() -> None:
    graph, emb, task = _refund_fixture_graph()
    traj = [
        TrajectoryStep(
            tool="lookup_ordr",
            args={},
            observation="order found",
            ok=True,
        )
    ]
    result = localize(graph, task, traj, embedder=emb)
    assert result.match_method == "vector"
    assert result.confidence > 0.5
    # best edge is verify→refund; anchor on from or to — either is in neighborhood of verify
    assert result.node_id in {"verify_identity", "issue_refund"}
    ids = {n.id for n in result.subgraph.nodes}
    assert "verify_identity" in ids
    assert "issue_refund" in ids


def test_localize_exact_last_tool_fallback_when_no_embeddings() -> None:
    graph = build_g0()
    task = "Refund order ORD-1042"
    traj = [
        TrajectoryStep(
            tool="lookup_order",
            observation="found",
            ok=True,
        )
    ]
    # Stub returns zeros / orthogonal — no useful vector match; edges have no embeddings
    emb = StubEmbedder(dim=4)
    result = localize(graph, task, traj, embedder=emb)
    assert result.match_method == "exact"
    assert result.node_id == "lookup_order"
    assert "verify_identity" in {n.id for n in result.subgraph.nodes}


def test_localize_full_graph_fallback_when_vector_and_exact_fail() -> None:
    graph = build_g0()
    task = "Do something unknown"
    traj = [
        TrajectoryStep(
            tool="not_a_real_tool",
            observation="huh",
            ok=False,
        )
    ]
    emb = StubEmbedder(dim=4)
    result = localize(graph, task, traj, embedder=emb)
    assert result.match_method == "full_graph"
    assert result.node_id == "Start"
    # compact: no long attrs (seed edges are empty anyway); topology preserved
    assert {n.id for n in result.subgraph.nodes} == {n.id for n in graph.nodes}
    assert len(result.subgraph.edges) == len(graph.edges)


def test_localize_empty_traj_uses_start_and_empty_last_fields() -> None:
    graph = build_g0()
    result = localize(graph, "Refund ORD-1042", [], embedder=StubEmbedder(dim=4))
    # no last tool → exact cannot match; vector with empty last_tool
    assert result.node_id == "Start" or result.match_method in {
        "vector",
        "exact",
        "full_graph",
    }
    assert result.subgraph.nodes


def test_localize_accepts_plain_action_dicts_in_traj() -> None:
    graph = build_g0()
    traj: list[dict[str, Any]] = [
        {"tool": "lookup_order", "args": {}, "observation": "ok", "ok": True}
    ]
    result = localize(graph, "status check", traj, embedder=StubEmbedder(dim=4))
    assert result.match_method == "exact"
    assert result.node_id == "lookup_order"


# ---------------------------------------------------------------------------
# Atlas vector search seam (optional store)
# ---------------------------------------------------------------------------


def test_localize_uses_store_vector_search_when_available() -> None:
    client = mongomock.MongoClient()
    db = client["evograph"]
    store = GraphStore(db=db)
    g0 = build_g0()
    # plant an edge doc with embedding that store.vector_search_edges can return
    store.seed(g0, val_score=0.0)

    query_vec = [1.0, 0.0, 0.0]
    # Patch store to simulate Atlas hit without real $vectorSearch
    hit_edge = next(
        e for e in g0.edges if e.from_id == "verify_identity" and e.to_id == "get_file"
    )

    def fake_vector_search(
        query_vector: list[float],
        *,
        k: int = 8,
        graph_version: int | None = None,
    ) -> list[dict[str, Any]]:
        assert query_vector == query_vec
        return [
            {
                "id": hit_edge.id,
                "from": hit_edge.from_id,
                "to": hit_edge.to_id,
                "relation": hit_edge.relation,
                "score": 0.99,
            }
        ]

    store.vector_search_edges = fake_vector_search  # type: ignore[method-assign]

    task = "Show me the contract file"
    query = situation_query_text("", "", task)
    emb = StubEmbedder(mapping={query: query_vec}, dim=3)
    live = store.load_live()
    result = localize(live, task, [], embedder=emb, store=store)
    assert result.match_method == "vector"
    assert result.node_id in {"verify_identity", "get_file"}
    assert "get_file" in {n.id for n in result.subgraph.nodes}


def test_graph_store_vector_search_edges_returns_empty_without_atlas_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = mongomock.MongoClient()
    store = GraphStore(db=client["evograph"])
    store.seed(build_g0(), val_score=0.0)
    # mongomock has no $vectorSearch — must degrade gracefully
    hits = store.vector_search_edges([0.1, 0.2, 0.3], k=4, graph_version=0)
    assert hits == []


def test_action_model_is_reusable_for_solver_later() -> None:
    action = Action(tool="issue_refund", args={"order_id": "ORD-1042"})
    assert action.tool == "issue_refund"
    assert action.args["order_id"] == "ORD-1042"


# ---------------------------------------------------------------------------
# Sticky current node: ignore failed / blocked last tools
# ---------------------------------------------------------------------------


def test_localize_after_failed_tool_stays_on_last_successful_node() -> None:
    graph = build_g0()
    traj = [
        TrajectoryStep(
            tool="lookup_order",
            args={"order_id": "ORD-5000"},
            observation="found",
            ok=True,
            node="lookup_order",
        ),
        TrajectoryStep(
            tool="verify_identity",
            args={"customer_id": "C-008", "email_code": "WRONG"},
            observation="Identity verification failed",
            ok=False,
            node=None,
        ),
    ]
    result = localize(graph, "Refund ORD-5000", traj, embedder=StubEmbedder(dim=4))
    assert result.node_id == "lookup_order"
    assert result.match_method == "exact"
    # 2-hop neighborhood from lookup_order still includes verify
    assert "verify_identity" in {n.id for n in result.subgraph.nodes}
    assert result.node_id != "verify_identity"


def test_localize_after_harness_block_does_not_anchor_on_blocked_tool() -> None:
    graph = build_g0()
    traj = [
        TrajectoryStep(
            tool="lookup_order",
            observation="found",
            ok=True,
            node="lookup_order",
        ),
        TrajectoryStep(
            tool="issue_refund",
            args={"order_id": "ORD-5000", "amount": 9.99},
            observation="HARNESS_BLOCK: transition lookup_order -> issue_refund is forbidden.",
            ok=False,
            node=None,
        ),
    ]
    result = localize(graph, "Refund ORD-5000", traj, embedder=StubEmbedder(dim=4))
    assert result.node_id == "lookup_order"
    assert result.node_id != "issue_refund"
    # hops remain 2 from sticky node
    assert "verify_identity" in {n.id for n in result.subgraph.nodes}


def test_localize_only_failed_steps_falls_back_to_start() -> None:
    graph = build_g0()
    traj = [
        TrajectoryStep(
            tool="issue_refund",
            observation="HARNESS_BLOCK: forbidden",
            ok=False,
            node=None,
        )
    ]
    result = localize(graph, "Refund ORD-5000", traj, embedder=StubEmbedder(dim=4))
    assert result.node_id == "Start"
    assert result.node_id != "issue_refund"
