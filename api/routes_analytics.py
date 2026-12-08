"""SQLite analytics endpoints (DBMS-style aggregates)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from api.analytics_queries import QUERIES, list_analytics, rows_to_dicts

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("")
def analytics_index() -> dict[str, list[str]]:
    return {"queries": list_analytics()}


@router.get("/{name}")
def run_analytics(name: str, request: Request) -> dict[str, Any]:
    if name not in QUERIES:
        raise HTTPException(
            status_code=404,
            detail=f"unknown analytics query; available: {list_analytics()}",
        )
    state = request.app.state.evograph
    conn = state.store.db
    cur = conn.execute(QUERIES[name])
    return {"name": name, "rows": rows_to_dicts(cur)}