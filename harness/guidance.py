"""Situational guidance Ψ: LLM verbalization + cache (PLAN §5.1 / §9)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from graph.cache import TRAJECTORY_WINDOW, GuidanceCache, make_query_hash
from graph.schema import Graph, TrajectoryStep
from harness.llm import ModelClient, ModelMessage, ModelResponse

# Locked prompts (PLAN §9)
GUIDANCE_SYSTEM_PROMPT = (
    "Given user task, last 3 steps, and this subgraph JSON, write ≤120 words: "
    "current goal, next legal moves, one pitfall. No tool-call syntax."
)

MAX_GUIDANCE_WORDS = 120


@dataclass
class GuidanceResult:
    text: str
    cache_hit: bool
    tokens: int = 0
    query_hash: str = ""
    node_id: str = ""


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


def truncate_words(text: str, max_words: int = MAX_GUIDANCE_WORDS) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]).strip()


def _subgraph_json(subgraph: Graph) -> str:
    payload = {
        "nodes": [
            {
                "id": n.id,
                "kind": n.kind,
                "label": n.label,
                "tool_name": n.tool_name,
            }
            for n in subgraph.nodes
        ],
        "edges": [
            {
                "from": e.from_id,
                "relation": e.relation,
                "to": e.to_id,
                "condition": e.condition,
                "guidance": e.guidance,
                "pitfalls": e.pitfalls,
                "enforced": e.enforced,
            }
            for e in subgraph.edges
        ],
    }
    return json.dumps(payload, separators=(",", ":"))


def _format_steps(traj: Sequence[TrajectoryStep | Mapping[str, Any]]) -> str:
    window = [_as_step(s) for s in list(traj)[-TRAJECTORY_WINDOW:]]
    if not window:
        return "(none)"
    lines = []
    for i, s in enumerate(window, start=1):
        lines.append(
            f"{i}. tool={s.tool} args={json.dumps(s.args, sort_keys=True)} "
            f"ok={s.ok} obs={s.observation[:200]}"
        )
    return "\n".join(lines)


def get_guidance(
    *,
    graph_version: int,
    node_id: str,
    subgraph: Graph,
    task: str,
    traj: Sequence[TrajectoryStep | Mapping[str, Any]],
    cache: GuidanceCache,
    model: ModelClient,
) -> GuidanceResult:
    """Return ≤120-word guidance; skip LLM on cache hit."""
    qh = make_query_hash(task, traj)
    cached = cache.get(graph_version, node_id, qh)
    if cached is not None:
        return GuidanceResult(
            text=cached,
            cache_hit=True,
            tokens=0,
            query_hash=qh,
            node_id=node_id,
        )

    user = (
        f"User task: {task}\n"
        f"Current node: {node_id}\n"
        f"Last {TRAJECTORY_WINDOW} steps:\n{_format_steps(traj)}\n"
        f"Subgraph JSON:\n{_subgraph_json(subgraph)}"
    )
    response: ModelResponse = model.complete(
        [
            ModelMessage(role="system", content=GUIDANCE_SYSTEM_PROMPT),
            ModelMessage(role="user", content=user),
        ],
        tools=None,
    )
    text = truncate_words(response.content or "")
    cache.set(graph_version, node_id, qh, text)
    return GuidanceResult(
        text=text,
        cache_hit=False,
        tokens=int(response.tokens or 0),
        query_hash=qh,
        node_id=node_id,
    )
