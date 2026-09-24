"""Evolution round endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from api.schemas import EvolveRoundResponse
from harness.evolve import run_round

router = APIRouter(tags=["evolve"])


@router.post("/evolve/round", response_model=EvolveRoundResponse)
def post_evolve_round(request: Request) -> EvolveRoundResponse:
    state = request.app.state.evograph
    state.round_counter += 1
    round_id = state.round_counter

    def run_split(split: str, graph: Any, **kwargs: Any) -> list[Any]:
        return state.run_split(split, graph, round_id=round_id)

    result = run_round(
        store=state.store,
        refiner=state.refiner,
        run_split=run_split,
        model=state.solver(),
        cache=state.cache,
        round_id=round_id,
    )

    state.events.publish(
        result.status,
        {
            "round": round_id,
            "version": result.version,
            "val_score": result.val_score,
            "test_score": result.test_score,
            "parent": result.parent,
            "rationale": result.rationale,
            "error": result.error,
        },
    )

    return EvolveRoundResponse(
        status=result.status,
        version=result.version,
        val_score=result.val_score,
        test_score=result.test_score,
        train_score=result.train_score,
        parent=result.parent,
        edits=result.edits,
        rationale=result.rationale,
        error=result.error,
    )
