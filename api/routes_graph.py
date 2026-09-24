"""Graph read endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from api.schemas import GraphResponse, MetricsResponse

router = APIRouter(tags=["graph"])


def _node_dict(n: Any) -> dict[str, Any]:
    return n.model_dump(mode="json")


def _edge_dict(e: Any) -> dict[str, Any]:
    d = e.model_dump(mode="json", by_alias=True)
    return d


@router.get("/graph", response_model=GraphResponse)
def get_graph(request: Request, version: int | None = None) -> GraphResponse:
    state = request.app.state.evograph
    try:
        graph = state.load_graph(version)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return GraphResponse(
        version=graph.version,
        nodes=[_node_dict(n) for n in graph.nodes],
        edges=[_edge_dict(e) for e in graph.edges],
    )


@router.get("/graph/versions")
def get_graph_versions(request: Request) -> list[dict[str, Any]]:
    state = request.app.state.evograph
    return [v.model_dump(mode="json") for v in state.store.list_versions()]


@router.get("/graph/diff")
def get_graph_diff(
    request: Request,
    from_version: int = Query(..., alias="from"),
    to: int = Query(...),
) -> dict[str, Any]:
    state = request.app.state.evograph
    try:
        diff = state.store.diff_versions(from_version, to)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "from_version": from_version,
        "to_version": to,
        "added_nodes": [_node_dict(n) for n in diff["added_nodes"]],
        "removed_nodes": [_node_dict(n) for n in diff["removed_nodes"]],
        "added_edges": [_edge_dict(e) for e in diff["added_edges"]],
        "removed_edges": [_edge_dict(e) for e in diff["removed_edges"]],
    }


@router.get("/metrics", response_model=MetricsResponse)
def get_metrics(request: Request, split: str | None = None) -> MetricsResponse:
    state = request.app.state.evograph
    by_version = state.store.aggregate_metrics(split=split)
    live_doc = state.store.db["graph_meta"].find_one({"_id": "live"})
    live = dict(live_doc) if live_doc else None
    if live and "_id" in live:
        live["id"] = str(live.pop("_id"))
    return MetricsResponse(by_version=by_version, live=live)
