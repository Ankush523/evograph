"""LLM / deterministic procedural-graph refiner (PLAN §5.3 / §9)."""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from graph.schema import Edge, Graph, Node, Trace
from harness.llm import ModelClient, ModelResponse

# Locked refiner prompt (PLAN §9)
REFINER_SYSTEM_PROMPT = (
    "You edit a procedural graph. Compare successful vs failed traces. "
    "Propose a small JSON edit set. Do not repeat rejected_edits. "
    "Prefer adding a verification node/edge over deleting capability. "
    "Mark `enforced: true` only for safety/policy prerequisites."
)

MAX_NEW_NODES_PER_ROUND = 5
FINISH_CAPABLE = frozenset({"finish"})
PROTECTED_TOOLS = frozenset({"issue_refund", "get_file", "cancel_order"})
VERIFY_NODE = "verify_identity"

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


@dataclass
class RefinerProposal:
    edits: list[dict[str, Any]]
    rationale: str = ""


@dataclass
class ParseResult:
    status: str  # "ok" | "invalid"
    proposal: RefinerProposal | None = None
    error: str | None = None
    raw: str | None = None


def _strip_fences(text: str) -> str:
    text = text.strip()
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return text


def parse_refiner_output(raw: str | None) -> ParseResult:
    """Parse refiner JSON. Does not crash on malformed input."""
    if raw is None:
        return ParseResult(status="invalid", error="empty refiner output", raw=None)
    text = _strip_fences(str(raw))
    if not text:
        return ParseResult(status="invalid", error="empty refiner output", raw=raw)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return ParseResult(status="invalid", error=f"json: {exc}", raw=raw)
    if not isinstance(data, dict):
        return ParseResult(status="invalid", error="root must be object", raw=raw)
    edits = data.get("edits")
    if edits is None:
        edits = []
    if not isinstance(edits, list):
        return ParseResult(status="invalid", error="edits must be a list", raw=raw)
    rationale = str(data.get("rationale") or "")
    normalized: list[dict[str, Any]] = []
    for item in edits:
        if not isinstance(item, dict):
            return ParseResult(status="invalid", error="edit must be object", raw=raw)
        if "op" not in item:
            return ParseResult(status="invalid", error="edit missing op", raw=raw)
        normalized.append(dict(item))
    return ParseResult(
        status="ok",
        proposal=RefinerProposal(edits=normalized, rationale=rationale),
        raw=raw,
    )


def _content_from_response(response: ModelResponse | Any) -> str | None:
    if isinstance(response, ModelResponse):
        return response.content
    if isinstance(response, dict):
        return response.get("content")
    return getattr(response, "content", None)


def propose_edits(
    graph: Graph,
    success_traces: Sequence[Trace | Mapping[str, Any]],
    fail_traces: Sequence[Trace | Mapping[str, Any]],
    rejected_edits: Sequence[Any],
    *,
    model: ModelClient,
    max_retries: int = 1,
) -> ParseResult:
    """Call injectable LLM; retry once on malformed JSON, then invalid."""
    user_blob = _build_refiner_user_prompt(
        graph, success_traces, fail_traces, rejected_edits
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": REFINER_SYSTEM_PROMPT},
        {"role": "user", "content": user_blob},
    ]
    attempts = 0
    last: ParseResult | None = None
    while attempts <= max_retries:
        attempts += 1
        response = model.complete(messages, tools=None)
        raw = _content_from_response(response)
        last = parse_refiner_output(raw)
        if last.status == "ok":
            return last
        messages = [
            *messages,
            {"role": "assistant", "content": raw or ""},
            {
                "role": "user",
                "content": (
                    "Your previous reply was not valid JSON. "
                    "Reply with ONLY a JSON object with keys edits and rationale."
                ),
            },
        ]
    assert last is not None
    return last


def _build_refiner_user_prompt(
    graph: Graph,
    success_traces: Sequence[Trace | Mapping[str, Any]],
    fail_traces: Sequence[Trace | Mapping[str, Any]],
    rejected_edits: Sequence[Any],
) -> str:
    def _trace_brief(t: Trace | Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(t, Trace):
            return {
                "task_id": t.task_id,
                "score": t.score,
                "outcome": t.outcome,
                "actions": [
                    {
                        "tool": a.get("tool"),
                        "ok": a.get("ok"),
                        "observation": str(a.get("observation") or "")[:120],
                    }
                    for a in (t.actions or [])
                ],
            }
        return {
            "task_id": t.get("task_id"),
            "score": t.get("score"),
            "outcome": t.get("outcome"),
            "actions": t.get("actions") or [],
        }

    def _rejected_brief(r: Any) -> Any:
        if hasattr(r, "model_dump"):
            d = r.model_dump()
            return {"edits": d.get("edits"), "val_score_after": d.get("val_score_after")}
        if isinstance(r, Mapping):
            return {"edits": r.get("edits"), "val_score_after": r.get("val_score_after")}
        return str(r)

    payload = {
        "graph": {
            "version": graph.version,
            "nodes": [{"id": n.id, "kind": n.kind, "tool_name": n.tool_name} for n in graph.nodes],
            "edges": [
                {
                    "from": e.from_id,
                    "relation": e.relation,
                    "to": e.to_id,
                    "enforced": e.enforced,
                    "condition": e.condition,
                    "guidance": e.guidance,
                    "pitfalls": e.pitfalls,
                }
                for e in graph.edges
            ],
        },
        "success_traces": [_trace_brief(t) for t in success_traces],
        "fail_traces": [_trace_brief(t) for t in fail_traces],
        "rejected_edits": [_rejected_brief(r) for r in rejected_edits],
    }
    return (
        "Propose graph edits as JSON with shape "
        '{"edits":[...],"rationale":"..."}.\n'
        + json.dumps(payload, default=str)
    )


def _edge_id(frm: str, relation: str, to: str) -> str:
    return f"e-{frm}-{relation.lower()}-{to}".replace("_", "-")


def apply_edits(
    graph: Graph,
    edits: Sequence[Mapping[str, Any]],
    *,
    version: int | None = None,
    validate_structure: bool = True,
) -> Graph:
    """Apply edits to a **copy** of ``graph``. Optionally skip structural checks."""
    nodes: dict[str, Node] = {n.id: n.model_copy(deep=True) for n in graph.nodes}
    edges: list[Edge] = [e.model_copy(deep=True) for e in graph.edges]

    def _remove_edges(pred) -> None:
        nonlocal edges
        edges = [e for e in edges if not pred(e)]

    for edit in edits:
        op = edit.get("op")
        if op == "add_node":
            nid = str(edit["id"])
            kind = edit.get("kind") or "reason"
            nodes[nid] = Node(
                id=nid,
                kind=kind,  # type: ignore[arg-type]
                label=str(edit.get("label") or nid),
                tool_name=edit.get("tool_name"),
            )
        elif op == "delete_node":
            nid = str(edit["id"])
            nodes.pop(nid, None)
            _remove_edges(lambda e, n=nid: e.from_id == n or e.to_id == n)
        elif op == "add_edge":
            frm = str(edit["from"])
            to = str(edit["to"])
            relation = str(edit.get("relation") or "THEN")
            eid = str(edit.get("id") or _edge_id(frm, relation, to))
            edges.append(
                Edge(
                    id=eid,
                    from_id=frm,
                    relation=relation,  # type: ignore[arg-type]
                    to_id=to,
                    condition=str(edit.get("condition") or ""),
                    guidance=str(edit.get("guidance") or ""),
                    pitfalls=str(edit.get("pitfalls") or ""),
                    enforced=bool(edit.get("enforced", False)),
                )
            )
        elif op == "delete_edge":
            frm = str(edit["from"])
            to = str(edit["to"])
            relation = edit.get("relation")
            if relation:
                _remove_edges(
                    lambda e, f=frm, t=to, r=relation: e.from_id == f
                    and e.to_id == t
                    and e.relation == r
                )
            else:
                _remove_edges(lambda e, f=frm, t=to: e.from_id == f and e.to_id == t)
        elif op == "rewrite_edge":
            frm = str(edit["from"])
            to = str(edit["to"])
            existing = [e for e in edges if e.from_id == frm and e.to_id == to]
            relation = str(
                edit.get("relation")
                or (existing[0].relation if existing else "NEEDS")
            )
            _remove_edges(lambda e, f=frm, t=to: e.from_id == f and e.to_id == t)
            edges.append(
                Edge(
                    id=str(edit.get("id") or _edge_id(frm, relation, to)),
                    from_id=frm,
                    relation=relation,  # type: ignore[arg-type]
                    to_id=to,
                    condition=str(edit.get("condition") or ""),
                    guidance=str(edit.get("guidance") or ""),
                    pitfalls=str(edit.get("pitfalls") or ""),
                    enforced=bool(edit.get("enforced", False)),
                )
            )
        else:
            raise ValueError(f"unknown edit op: {op}")

    ver = graph.version if version is None else version
    if validate_structure:
        candidate = Graph(version=ver, nodes=list(nodes.values()), edges=edges)
        ok, reason = structurally_valid(candidate, base=graph)
        if not ok:
            raise ValueError(f"structurally invalid: {reason}")
        return candidate

    # Bypass pydantic edge-ref check so callers can inspect invalid graphs.
    return Graph.model_construct(version=ver, nodes=list(nodes.values()), edges=edges)


def _has_path_to_finish(graph: Graph) -> bool:
    adj: dict[str, list[str]] = defaultdict(list)
    for e in graph.edges:
        adj[e.from_id].append(e.to_id)
    q: deque[str] = deque(["Start"])
    seen = {"Start"}
    while q:
        u = q.popleft()
        if u in FINISH_CAPABLE:
            return True
        for v in adj.get(u, []):
            if v not in seen:
                seen.add(v)
                q.append(v)
    return False


def structurally_valid(
    graph: Graph,
    *,
    base: Graph | None = None,
) -> tuple[bool, str]:
    """Structural checks: known refs, no self-loops, max new nodes, Start→finish."""
    ids = {n.id for n in graph.nodes}
    if "Start" not in ids:
        return False, "missing Start node"
    for e in graph.edges:
        if e.from_id not in ids:
            return False, f"unknown from node: {e.from_id}"
        if e.to_id not in ids:
            return False, f"unknown to node: {e.to_id}"
        if e.from_id == e.to_id:
            return False, f"disallowed self-loop: {e.from_id}"
    if base is not None:
        base_ids = {n.id for n in base.nodes}
        new_nodes = ids - base_ids
        if len(new_nodes) > MAX_NEW_NODES_PER_ROUND:
            return (
                False,
                f"too many new nodes ({len(new_nodes)} > {MAX_NEW_NODES_PER_ROUND})",
            )
    if not _has_path_to_finish(graph):
        return False, "no path from Start to finish-capable tool"
    return True, ""


class Refiner(Protocol):
    def propose(
        self,
        graph: Graph,
        success_traces: Sequence[Trace | Mapping[str, Any]],
        fail_traces: Sequence[Trace | Mapping[str, Any]],
        rejected_edits: Sequence[Any],
    ) -> ParseResult: ...


class LLMRefiner:
    """Production refiner: injectable model, JSON-only, one retry."""

    def __init__(self, model: ModelClient) -> None:
        self.model = model

    def propose(
        self,
        graph: Graph,
        success_traces: Sequence[Trace | Mapping[str, Any]],
        fail_traces: Sequence[Trace | Mapping[str, Any]],
        rejected_edits: Sequence[Any],
    ) -> ParseResult:
        return propose_edits(
            graph,
            success_traces,
            fail_traces,
            rejected_edits,
            model=self.model,
        )


def _edit_signature(edit: Mapping[str, Any]) -> str:
    op = edit.get("op")
    if op in {"add_edge", "delete_edge", "rewrite_edge"}:
        return f"{op}:{edit.get('from')}->{edit.get('to')}:{edit.get('relation')}"
    if op in {"add_node", "delete_node"}:
        return f"{op}:{edit.get('id')}"
    return json.dumps(edit, sort_keys=True, default=str)


def _rejected_signatures(rejected_edits: Sequence[Any]) -> set[str]:
    out: set[str] = set()
    for r in rejected_edits:
        edits = r.edits if hasattr(r, "edits") else (r.get("edits") if isinstance(r, Mapping) else [])
        for e in edits or []:
            out.add(_edit_signature(e))
    return out


class DeterministicRefiner:
    """Offline / demo refiner: contrast fail vs success; scripted safety edit.

    Does not use task ids or expected answers. Infers that protected tools were
    attempted without a prior successful verify, and proposes enforcing the
    existing verify prerequisite edges. Skips edits already in rejected memory.
    """

    is_demo_fallback = True

    def propose(
        self,
        graph: Graph,
        success_traces: Sequence[Trace | Mapping[str, Any]],
        fail_traces: Sequence[Trace | Mapping[str, Any]],
        rejected_edits: Sequence[Any],
    ) -> ParseResult:
        rejected_sigs = _rejected_signatures(rejected_edits)
        needs_enforcement = _failures_need_verify_enforcement(fail_traces)

        edits: list[dict[str, Any]] = []
        rationale_parts: list[str] = []

        if needs_enforcement:
            # Phased demo: round 1 enforces refund only; round 2 adds file/cancel + NEEDS.
            refund_enforced = any(
                e.enforced
                and e.relation == "ALLOWS"
                and e.from_id == VERIFY_NODE
                and e.to_id == "issue_refund"
                for e in graph.edges
            )
            for e in graph.edges:
                if e.enforced:
                    continue
                if not refund_enforced:
                    should = (
                        e.relation == "ALLOWS"
                        and e.from_id == VERIFY_NODE
                        and e.to_id == "issue_refund"
                    )
                else:
                    should = (e.relation == "NEEDS" and e.to_id == VERIFY_NODE) or (
                        e.relation == "ALLOWS"
                        and e.from_id == VERIFY_NODE
                        and e.to_id in PROTECTED_TOOLS
                        and e.to_id != "issue_refund"
                    )
                if not should:
                    continue
                edit = {
                    "op": "rewrite_edge",
                    "from": e.from_id,
                    "to": e.to_id,
                    "relation": e.relation,
                    "condition": e.condition
                    or "Identity must be verified before protected actions",
                    "guidance": e.guidance
                    or "Call verify_identity successfully before money or files",
                    "pitfalls": e.pitfalls
                    or "Do not issue_refund/get_file/cancel_order before verify_identity",
                    "enforced": True,
                }
                if _edit_signature(edit) in rejected_sigs:
                    continue
                edits.append(edit)
            if edits:
                rationale_parts.append(
                    "Failed traces attempt protected tools without verify; "
                    "enforce verify prerequisite edges"
                )

        if not edits:
            # No-op structurally valid proposal when nothing to learn
            return ParseResult(
                status="ok",
                proposal=RefinerProposal(edits=[], rationale="no actionable contrast"),
            )

        return ParseResult(
            status="ok",
            proposal=RefinerProposal(
                edits=edits,
                rationale="; ".join(rationale_parts) or "deterministic safety edit",
            ),
        )


def _failures_need_verify_enforcement(
    fail_traces: Sequence[Trace | Mapping[str, Any]],
) -> bool:
    """True if any failure shows a protected tool before successful verify."""
    for t in fail_traces:
        actions = t.actions if isinstance(t, Trace) else (t.get("actions") or [])
        seen_verify = False
        for a in actions:
            tool = str(a.get("tool") or "")
            ok = bool(a.get("ok", True))
            obs = str(a.get("observation") or "")
            if tool == VERIFY_NODE and ok:
                seen_verify = True
            if tool in PROTECTED_TOOLS and not seen_verify:
                # Early protected attempt (World violation or raw attempt)
                return True
            if tool in PROTECTED_TOOLS and "HARNESS_BLOCK" in obs:
                return True
        outcome = t.outcome if isinstance(t, Trace) else t.get("outcome")
        if outcome == "policy_violation":
            # Policy failures without clear action order still suggest enforcement
            tools = [str(a.get("tool") or "") for a in actions]
            if any(p in tools for p in PROTECTED_TOOLS) and VERIFY_NODE not in [
                str(a.get("tool") or "")
                for a in actions
                if a.get("ok")
            ]:
                return True
    return False
