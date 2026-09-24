"""API request/response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class RunRequest(BaseModel):
    task_id: str | None = None
    prompt: str | None = None
    split: Literal["train", "val", "test"] | None = None
    graph_version: int | None = None
    use_guidance: bool = True


class RunResponse(BaseModel):
    task_id: str
    split: str
    graph_version: int
    score: float
    outcome: str
    steps: int
    tokens: int
    guidance_cache_hits: int
    enforced_blocks: int
    trace_id: str | None = None


class EvolveRoundResponse(BaseModel):
    status: str
    version: int | None = None
    val_score: float | None = None
    test_score: float | None = None
    train_score: float | None = None
    parent: int | None = None
    edits: list[dict[str, Any]] | None = None
    rationale: str = ""
    error: str | None = None


class GraphResponse(BaseModel):
    version: int
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]


class MetricsResponse(BaseModel):
    by_version: list[dict[str, Any]]
    live: dict[str, Any] | None = None


class TraceListResponse(BaseModel):
    traces: list[dict[str, Any]]


class DiffQuery(BaseModel):
    from_version: int = Field(alias="from")
    to_version: int = Field(alias="to")

    model_config = {"populate_by_name": True}
