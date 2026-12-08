"""Evolution round orchestrator + validation gate (PLAN §5.3)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from graph.cache import GuidanceCache
from graph.schema import Graph, GraphMeta, RejectedEdit, Trace
from graph.store import GraphStore
from harness.refiner import (
    DeterministicRefiner,
    LLMRefiner,
    ParseResult,
    Refiner,
    apply_edits,
    structurally_valid,
)
from harness.scoring import mean_score

RunSplitFn = Callable[..., list[Trace]]


@dataclass
class RoundResult:
    status: str  # committed | rejected | invalid
    version: int | None = None
    val_score: float | None = None
    test_score: float | None = None
    train_score: float | None = None
    parent: int | None = None
    edits: list[dict[str, Any]] | None = None
    rationale: str = ""
    error: str | None = None


def _as_trace(t: Trace | dict[str, Any]) -> Trace:
    return t if isinstance(t, Trace) else Trace(**{k: v for k, v in t.items() if k != "_id"})


def split_success_fail(
    traces: Sequence[Trace],
) -> tuple[list[Trace], list[Trace]]:
    success: list[Trace] = []
    fail: list[Trace] = []
    for t in traces:
        if t.score > 0.0 and t.outcome == "success":
            success.append(t)
        else:
            fail.append(t)
    return success, fail


def _live_val_score(store: GraphStore) -> float:
    meta = store.live_meta()
    if meta is None:
        return 0.0
    return float(meta.get("val_score") or 0.0)


def _persist_round(
    store: GraphStore,
    round_id: int,
    parent: int,
    result: RoundResult,
) -> None:
    store.persist_evolve_round(
        round_number=round_id,
        parent_version=parent,
        candidate_version=result.version,
        status=result.status,
        val_score=result.val_score,
        test_score=result.test_score,
        train_score=result.train_score,
        rationale=result.rationale,
        error=result.error,
    )


def run_round(
    *,
    store: GraphStore,
    refiner: Refiner | None = None,
    run_split: RunSplitFn,
    model: Any | None = None,
    cache: GuidanceCache | None = None,
    round_id: int = 0,
    current_val: float | None = None,
) -> RoundResult:
    """One evolution round: train → refine → validate → val gate → optional test.

    Test is evaluated **only after commit**. Gate uses val only.
    """
    live = store.load_live()
    parent = live.version
    live_val = current_val if current_val is not None else _live_val_score(store)

    train_traces = list(
        run_split("train", live, store=store, cache=cache, model=model, round_id=round_id)
    )
    train_score = mean_score(train_traces)
    success, fail = split_success_fail(train_traces)
    rejected = store.list_rejected_edits(as_models=True)

    if refiner is None:
        if model is None:
            raise ValueError("refiner or model is required")
        if getattr(model, "is_demo_fallback", False):
            refiner = DeterministicRefiner()
        else:
            refiner = LLMRefiner(model)

    parse: ParseResult = refiner.propose(live, success, fail, rejected)
    if parse.status != "ok" or parse.proposal is None:
        result = RoundResult(
            status="invalid",
            version=None,
            val_score=None,
            parent=parent,
            train_score=train_score,
            error=parse.error or "refiner parse invalid",
        )
        _persist_round(store, round_id, parent, result)
        return result

    edits = list(parse.proposal.edits)
    rationale = parse.proposal.rationale

    if not edits:
        result = RoundResult(
            status="invalid",
            version=None,
            parent=parent,
            train_score=train_score,
            edits=[],
            rationale=rationale,
            error="empty edit set",
        )
        _persist_round(store, round_id, parent, result)
        return result

    candidate_version = parent + 1
    try:
        candidate = apply_edits(
            live, edits, version=candidate_version, validate_structure=False
        )
    except Exception as exc:  # noqa: BLE001
        result = RoundResult(
            status="invalid",
            parent=parent,
            train_score=train_score,
            edits=edits,
            rationale=rationale,
            error=str(exc),
        )
        _persist_round(store, round_id, parent, result)
        return result

    ok, reason = structurally_valid(candidate, base=live)
    if not ok:
        result = RoundResult(
            status="invalid",
            parent=parent,
            train_score=train_score,
            edits=edits,
            rationale=rationale,
            error=reason,
        )
        _persist_round(store, round_id, parent, result)
        return result

    store.write_candidate_snapshot(
        candidate,
        GraphMeta(
            version=candidate_version,
            parent=parent,
            status="candidate",
            val_score=0.0,
            train_score=train_score,
            edits=edits,
            reason=rationale,
            notes=f"round {round_id} candidate",
        ),
    )

    val_traces = list(
        run_split(
            "val",
            candidate,
            store=store,
            cache=cache,
            model=model,
            round_id=round_id,
        )
    )
    s_val = mean_score(val_traces)

    if s_val >= live_val:
        notes = f"round {round_id}: {rationale}"[:200]
        store.promote_live(
            candidate_version,
            val_score=s_val,
            notes=notes,
        )
        test_traces = list(
            run_split(
                "test",
                candidate,
                store=store,
                cache=cache,
                model=model,
                round_id=round_id,
            )
        )
        s_test = mean_score(test_traces)
        store.update_live_scores(
            candidate_version,
            val_score=s_val,
            test_score=s_test,
            notes=notes,
        )
        result = RoundResult(
            status="committed",
            version=candidate_version,
            val_score=s_val,
            test_score=s_test,
            train_score=train_score,
            parent=parent,
            edits=edits,
            rationale=rationale,
        )
        _persist_round(store, round_id, parent, result)
        return result

    store.persist_rejected_edit(
        RejectedEdit(
            from_version=parent,
            proposed_version=candidate_version,
            edits=edits,
            val_score_before=live_val,
            val_score_after=s_val,
            train_context_excerpt=rationale[:500],
        )
    )
    store.mark_version_status(
        candidate_version,
        "rejected",
        val_score=s_val,
        reason=rationale,
    )
    result = RoundResult(
        status="rejected",
        version=candidate_version,
        val_score=s_val,
        train_score=train_score,
        parent=parent,
        edits=edits,
        rationale=rationale,
    )
    _persist_round(store, round_id, parent, result)
    return result