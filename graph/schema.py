"""Pydantic models for the procedural graph (PLAN §4)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

NodeKind = Literal["tool", "reason", "status"]
EdgeRelation = Literal["LOOKS_UP", "NEEDS", "ALLOWS", "THEN"]
# PLAN §4 lists committed/rejected/invalid. "candidate" covers a snapshot that
# is persisted and evaluable but not yet promoted to live.
VersionStatus = Literal["candidate", "committed", "rejected", "invalid"]
Split = Literal["train", "val", "test"]
Outcome = Literal["success", "failed_goal", "policy_violation"]


class Node(BaseModel):
    id: str
    kind: NodeKind
    label: str
    tool_name: str | None = None
    embedding: list[float] | None = None
    created_at: datetime | None = None

    @model_validator(mode="after")
    def _tool_nodes_need_tool_name(self) -> Node:
        if self.kind == "tool" and not self.tool_name:
            raise ValueError("tool nodes require tool_name")
        return self


class Edge(BaseModel):
    id: str
    from_id: str = Field(alias="from")
    relation: EdgeRelation
    to_id: str = Field(alias="to")
    condition: str = ""
    guidance: str = ""
    pitfalls: str = ""
    enforced: bool = False
    embedding: list[float] | None = None

    model_config = {"populate_by_name": True}


class Graph(BaseModel):
    version: int
    nodes: list[Node]
    edges: list[Edge]

    @model_validator(mode="after")
    def _edges_reference_known_nodes(self) -> Graph:
        ids = {n.id for n in self.nodes}
        for edge in self.edges:
            if edge.from_id not in ids:
                raise ValueError(f"edge from unknown node: {edge.from_id}")
            if edge.to_id not in ids:
                raise ValueError(f"edge to unknown node: {edge.to_id}")
        return self


class GraphMeta(BaseModel):
    version: int
    val_score: float = 0.0
    test_score: float | None = None
    committed_at: datetime | None = None
    notes: str = ""
    parent: int | None = None
    status: VersionStatus = "committed"
    train_score: float | None = None
    edits: list[dict[str, Any]] = Field(default_factory=list)
    reason: str = ""


class VersionSummary(BaseModel):
    version: int
    parent: int | None = None
    status: VersionStatus = "committed"
    val_score: float | None = None
    train_score: float | None = None
    test_score: float | None = None
    edits: list[dict[str, Any]] = Field(default_factory=list)
    reason: str = ""
    notes: str = ""
    node_count: int | None = None
    edge_count: int | None = None
    created_at: datetime | None = None


class Trace(BaseModel):
    """One episode record (PLAN §4 `traces`)."""

    split: Split
    task_id: str
    graph_version: int
    round: int = 0
    score: float
    steps: int = 0
    tokens: int = 0
    guidance_cache_hits: int = 0
    enforced_blocks: int = 0
    messages: list[dict[str, Any]] = Field(default_factory=list)
    actions: list[dict[str, Any]] = Field(default_factory=list)
    outcome: Outcome
    created_at: datetime | None = None


class RejectedEdit(BaseModel):
    """Negative memory for a candidate that failed the gate (PLAN §4)."""

    from_version: int
    proposed_version: int
    edits: list[dict[str, Any]] = Field(default_factory=list)
    val_score_before: float
    val_score_after: float
    train_context_excerpt: str = ""
    created_at: datetime | None = None


# ---------------------------------------------------------------------------
# Runtime step types (localize / enforce / future solver)
# ---------------------------------------------------------------------------

MatchMethod = Literal["vector", "exact", "full_graph"]


class Action(BaseModel):
    """Solver-proposed tool call (before World executes it)."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class TrajectoryStep(BaseModel):
    """One recorded step in an episode trajectory."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    observation: str = ""
    ok: bool = True
    node: str | None = None
    t: int | None = None


class Block(BaseModel):
    """Harness refusal: tool must not be invoked (PLAN §5.1)."""

    text: str
    to_tool: str
    from_node: str | None = None
    pitfalls: str = ""


class LocalizeResult(BaseModel):
    """Localization output: anchor node + neighborhood subgraph."""

    node_id: str
    subgraph: Graph
    match_method: MatchMethod
    confidence: float = 0.0
