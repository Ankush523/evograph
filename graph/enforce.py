"""Harness enforcement: block illegal transitions before World runs (Task 3)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from graph.schema import Action, Block, Graph, TrajectoryStep

# Protected money/file tools (PLAN §3 / Task 3). Ownership stays in World.
PROTECTED_TOOLS = frozenset({"issue_refund", "get_file", "cancel_order"})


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


def _as_action(raw: Action | Mapping[str, Any]) -> Action:
    if isinstance(raw, Action):
        return raw
    return Action(tool=str(raw.get("tool", "")), args=dict(raw.get("args") or {}))


def build_required_before(graph: Graph) -> dict[str, set[str]]:
    """Map tool → prerequisite node ids from enforced NEEDS / ALLOWS.

    - Enforced ``ALLOWS`` A→B: A is required before B.
    - Enforced ``NEEDS`` A→B: B is required before every tool that B ``ALLOWS``
      (enforced or not), so sparse seeds still protect refund/file/cancel.
    """
    required: dict[str, set[str]] = defaultdict(set)
    allows_from: dict[str, list[str]] = defaultdict(list)

    for edge in graph.edges:
        if edge.relation == "ALLOWS":
            allows_from[edge.from_id].append(edge.to_id)

    for edge in graph.edges:
        if not edge.enforced:
            continue
        if edge.relation == "ALLOWS":
            required[edge.to_id].add(edge.from_id)
        elif edge.relation == "NEEDS":
            # B must precede tools that B allows.
            for allowed in allows_from.get(edge.to_id, []):
                required[allowed].add(edge.to_id)

    return {k: set(v) for k, v in required.items()}


def _successful_tools(
    traj: Sequence[TrajectoryStep | Mapping[str, Any]],
) -> set[str]:
    ok_tools: set[str] = set()
    for raw in traj:
        step = _as_step(raw)
        if step.ok:
            ok_tools.add(step.tool)
            if step.node:
                ok_tools.add(step.node)
    return ok_tools


def _pitfalls_for_prereq(graph: Graph, prereq: str, tool: str) -> str:
    for edge in graph.edges:
        if not edge.enforced:
            continue
        if edge.relation == "ALLOWS" and edge.from_id == prereq and edge.to_id == tool:
            if edge.pitfalls:
                return edge.pitfalls
        if edge.relation == "NEEDS" and edge.to_id == prereq:
            if edge.pitfalls:
                return edge.pitfalls
    return ""


def _current_node(
    traj: Sequence[TrajectoryStep | Mapping[str, Any]],
) -> str:
    if not traj:
        return "Start"
    step = _as_step(traj[-1])
    return step.node or step.tool or "Start"


def is_enforced_illegal(
    graph: Graph,
    traj: Sequence[TrajectoryStep | Mapping[str, Any]],
    action: Action | Mapping[str, Any],
) -> Block | None:
    """Return a Block if ``action`` violates enforced prerequisites; else None.

    Pure decision: never invokes World. Ownership / mutation checks remain
    World scoring law (PLAN §15).
    """
    act = _as_action(action)
    tool = act.tool
    if tool not in PROTECTED_TOOLS:
        return None

    required = build_required_before(graph)
    prereqs = required.get(tool, set())
    if not prereqs:
        return None

    succeeded = _successful_tools(traj)
    missing = sorted(p for p in prereqs if p not in succeeded)
    if not missing:
        return None

    prereq = missing[0]
    pitfalls = _pitfalls_for_prereq(graph, prereq, tool)
    u = _current_node(traj)
    pitfall_suffix = f" {pitfalls}" if pitfalls else f" Require successful {prereq} first."
    text = (
        f"HARNESS_BLOCK: transition {u} -> {tool} is forbidden.{pitfall_suffix}"
    )
    return Block(
        text=text.strip(),
        to_tool=tool,
        from_node=u,
        pitfalls=pitfalls or f"Require successful {prereq} before {tool}",
    )
