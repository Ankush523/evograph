"""Aggregate episode scores for evolution gate (PLAN §5.3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from graph.schema import Trace


def mean_score(traces: Sequence[Trace | Any]) -> float:
    """Mean of ``score`` over traces; 0.0 if empty."""
    if not traces:
        return 0.0
    total = 0.0
    for t in traces:
        if hasattr(t, "score"):
            total += float(t.score)
        else:
            total += float(t.get("score", 0.0))
    return total / len(traces)


def score_traces(traces: Sequence[Trace | Any]) -> float:
    """Alias for :func:`mean_score` (S_val / S_test)."""
    return mean_score(traces)


def summarize_split(traces: Sequence[Trace | Any]) -> dict[str, Any]:
    scores = [
        float(t.score if hasattr(t, "score") else t.get("score", 0.0)) for t in traces
    ]
    steps = [
        float(t.steps if hasattr(t, "steps") else t.get("steps", 0) or 0) for t in traces
    ]
    tokens = [
        float(t.tokens if hasattr(t, "tokens") else t.get("tokens", 0) or 0)
        for t in traces
    ]
    blocks = sum(
        int(
            t.enforced_blocks
            if hasattr(t, "enforced_blocks")
            else t.get("enforced_blocks", 0) or 0
        )
        for t in traces
    )
    return {
        "n": len(traces),
        "mean_score": mean_score(traces),
        "mean_steps": (sum(steps) / len(steps)) if steps else 0.0,
        "mean_tokens": (sum(tokens) / len(tokens)) if tokens else 0.0,
        "enforced_blocks": blocks,
        "per_task": [
            {
                "task_id": (t.task_id if hasattr(t, "task_id") else t.get("task_id")),
                "score": (t.score if hasattr(t, "score") else t.get("score")),
                "outcome": (t.outcome if hasattr(t, "outcome") else t.get("outcome")),
                "enforced_blocks": (
                    t.enforced_blocks
                    if hasattr(t, "enforced_blocks")
                    else t.get("enforced_blocks", 0)
                ),
            }
            for t in traces
        ],
    }
