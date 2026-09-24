"""Localize agent on the procedural graph (vector → exact → compact full)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from graph.embed import Embedder, cosine_similarity
from graph.schema import (
    Edge,
    Graph,
    LocalizeResult,
    Node,
    TrajectoryStep,
)

HOPS = 2
VECTOR_K = 8


def situation_query_text(
    last_tool: str, last_observation: str, user_task: str
) -> str:
    """Exact situation string embedded for Atlas / in-memory vector search."""
    return f"{last_tool} | {last_observation} | {user_task}"


def _as_step(raw: TrajectoryStep | Mapping[str, Any]) -> TrajectoryStep:
    if isinstance(raw, TrajectoryStep):
        return raw
    return TrajectoryStep(
        tool=str(raw.get("tool", "")),
        args=dict(raw.get("args") or {}),
        observation=str(raw.get("observation") or ""),
        ok=bool(raw.get("ok", True)),
        node=raw.get("node"),
        t=raw.get("t"),
    )


def _last_successful_step(
    traj: Sequence[TrajectoryStep | Mapping[str, Any]],
) -> TrajectoryStep | None:
    """Most recent ok step. Failed / HARNESS_BLOCK tools must not re-anchor."""
    for raw in reversed(list(traj)):
        step = _as_step(raw)
        if step.ok:
            return step
    return None


def _last_tool_and_obs(
    traj: Sequence[TrajectoryStep | Mapping[str, Any]],
) -> tuple[str, str]:
    """Situation fields from the last *successful* step (sticky current node)."""
    step = _last_successful_step(traj)
    if step is None:
        return "", ""
    # Prefer recorded node id so a failed later tool cannot drift the anchor.
    tool = step.node or step.tool
    return tool, step.observation


def neighborhood(graph: Graph, node_id: str, hops: int = HOPS) -> Graph:
    """Directed outgoing ``hops``-neighborhood rooted at ``node_id``."""
    by_from: dict[str, list[Edge]] = {}
    for edge in graph.edges:
        by_from.setdefault(edge.from_id, []).append(edge)

    keep_nodes: set[str] = {node_id}
    frontier = {node_id}
    kept_edges: list[Edge] = []

    for _ in range(hops):
        nxt: set[str] = set()
        for u in frontier:
            for edge in by_from.get(u, []):
                kept_edges.append(edge)
                if edge.to_id not in keep_nodes:
                    nxt.add(edge.to_id)
                keep_nodes.add(edge.to_id)
        frontier = nxt
        if not frontier:
            break

    nodes = [n for n in graph.nodes if n.id in keep_nodes]
    # Deduplicate edges while preserving order
    seen: set[str] = set()
    edges: list[Edge] = []
    for e in kept_edges:
        if e.id in seen:
            continue
        seen.add(e.id)
        edges.append(e)
    return Graph(version=graph.version, nodes=nodes, edges=edges)


def compact_graph(graph: Graph) -> Graph:
    """Node ids + edge triples only (no long condition/guidance/pitfalls)."""
    nodes = [
        Node(
            id=n.id,
            kind=n.kind,
            label=n.label,
            tool_name=n.tool_name,
            embedding=None,
            created_at=n.created_at,
        )
        for n in graph.nodes
    ]
    edges = [
        Edge(
            id=e.id,
            from_id=e.from_id,
            relation=e.relation,
            to_id=e.to_id,
            condition="",
            guidance="",
            pitfalls="",
            enforced=e.enforced,
            embedding=None,
        )
        for e in graph.edges
    ]
    return Graph(version=graph.version, nodes=nodes, edges=edges)


def _anchor_from_edge_hit(
    graph: Graph, from_id: str, to_id: str
) -> str:
    """Prefer ``from`` as localization anchor when both endpoints exist."""
    ids = {n.id for n in graph.nodes}
    if from_id in ids:
        return from_id
    if to_id in ids:
        return to_id
    return from_id or to_id or "Start"


def _in_memory_vector_hit(
    graph: Graph, query_vec: list[float], *, k: int = VECTOR_K
) -> tuple[str, float] | None:
    scored: list[tuple[float, str, str]] = []
    for edge in graph.edges:
        if not edge.embedding:
            continue
        score = cosine_similarity(query_vec, edge.embedding)
        scored.append((score, edge.from_id, edge.to_id))
    if not scored:
        return None
    scored.sort(key=lambda t: t[0], reverse=True)
    best = scored[0]
    if best[0] <= 0.0:
        return None
    anchor = _anchor_from_edge_hit(graph, best[1], best[2])
    return anchor, float(best[0])


def _exact_tool_match(graph: Graph, last_tool: str) -> str | None:
    if not last_tool:
        return None
    for node in graph.nodes:
        if node.tool_name == last_tool or node.id == last_tool:
            return node.id
    return None


def localize(
    graph: Graph,
    task: str,
    traj: Sequence[TrajectoryStep | Mapping[str, Any]],
    *,
    embedder: Embedder | None = None,
    store: Any | None = None,
    k: int = VECTOR_K,
) -> LocalizeResult:
    """Localize on ``graph``: vector → exact last-successful-tool → compact full.

    Failed and HARNESS_BLOCK steps are ignored when deriving the last tool /
    node. The agent stays on the last successful node (sticky ``u``). Hop
    neighborhood remains ``h=2``.

    When ``store`` is provided and supports ``vector_search_edges``, Atlas
    Vector Search is tried first. Otherwise (and in unit tests) cosine over
    already-loaded ``edge.embedding`` values is used.
    """
    last_tool, last_obs = _last_tool_and_obs(traj)
    query_text = situation_query_text(last_tool, last_obs, task)

    # --- Vector path ---
    if embedder is not None:
        query_vec = embedder.embed(query_text)[0]
        atlas_hit = _atlas_vector_hit(store, graph, query_vec, k=k)
        if atlas_hit is not None:
            node_id, confidence = atlas_hit
            return LocalizeResult(
                node_id=node_id,
                subgraph=neighborhood(graph, node_id, hops=HOPS),
                match_method="vector",
                confidence=confidence,
            )
        mem_hit = _in_memory_vector_hit(graph, query_vec, k=k)
        if mem_hit is not None:
            node_id, confidence = mem_hit
            return LocalizeResult(
                node_id=node_id,
                subgraph=neighborhood(graph, node_id, hops=HOPS),
                match_method="vector",
                confidence=confidence,
            )

    # --- Exact last-successful-tool fallback ---
    exact = _exact_tool_match(graph, last_tool)
    if exact is not None:
        return LocalizeResult(
            node_id=exact,
            subgraph=neighborhood(graph, exact, hops=HOPS),
            match_method="exact",
            confidence=1.0,
        )

    # --- Compact full-graph fallback ---
    start = "Start" if any(n.id == "Start" for n in graph.nodes) else graph.nodes[0].id
    return LocalizeResult(
        node_id=start,
        subgraph=compact_graph(graph),
        match_method="full_graph",
        confidence=0.0,
    )


def _atlas_vector_hit(
    store: Any | None,
    graph: Graph,
    query_vec: list[float],
    *,
    k: int,
) -> tuple[str, float] | None:
    if store is None or not hasattr(store, "vector_search_edges"):
        return None
    try:
        hits = store.vector_search_edges(
            query_vec, k=k, graph_version=graph.version
        )
    except Exception:
        return None
    if not hits:
        return None
    top = hits[0]
    from_id = str(top.get("from") or "")
    to_id = str(top.get("to") or "")
    score = float(top.get("score") or top.get("similarity") or 0.0)
    if score <= 0.0 and ("score" not in top and "similarity" not in top):
        score = 1.0
    anchor = _anchor_from_edge_hit(graph, from_id, to_id)
    return anchor, score
