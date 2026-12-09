"""Acme task fixtures for the dashboard."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request

from api.deps import _load_tasks

router = APIRouter(tags=["tasks"])


@router.get("/tasks")
def list_tasks(
    request: Request,
    split: str | None = Query(default=None, pattern="^(train|val|test)$"),
) -> dict[str, Any]:
    del request
    tasks = _load_tasks(split)
    return {"tasks": tasks, "count": len(tasks)}