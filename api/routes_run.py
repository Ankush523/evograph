"""POST /run and trace listing."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from api.deps import _load_tasks
from api.schemas import RunRequest, RunResponse, TraceListResponse
from env.world import World
from harness.llm import RuleBasedModel
from harness.solver import run_episode

router = APIRouter(tags=["run"])


def _serialize_trace_doc(doc: dict[str, Any]) -> dict[str, Any]:
    out = dict(doc)
    if "_id" in out:
        out["trace_id"] = str(out.pop("_id"))
    return out


@router.post("/run", response_model=RunResponse)
def post_run(body: RunRequest, request: Request) -> RunResponse:
    state = request.app.state.evograph

    try:
        task_id = state.resolve_task(body.task_id, body.prompt)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    graph = state.load_graph(body.graph_version)
    world = World()
    reset = world.reset(task_id)
    split = body.split or str(reset["split"])

    if body.split and body.split != reset["split"]:
        raise HTTPException(
            status_code=400,
            detail=f"task {task_id} belongs to split {reset['split']}, not {body.split}",
        )

    model = state.solver()
    task_row = next((t for t in _load_tasks() if t["id"] == task_id), None)
    if isinstance(model, RuleBasedModel) and task_row:
        model.bind_task(task_row)

    def on_event(event_type: str, payload: dict[str, Any]) -> None:
        state.events.publish(event_type, payload)

    trace = run_episode(
        task_id,
        graph,
        world=world,
        model=model,
        guidance_model=state.guidance() if body.use_guidance else model,
        store=state.store,
        cache=state.cache if body.use_guidance else None,
        use_guidance=body.use_guidance,
        persist=True,
        on_event=on_event,
    )

    docs = state.store.list_traces(task_id=task_id, graph_version=graph.version)
    trace_id = str(docs[-1]["_id"]) if docs else None

    return RunResponse(
        task_id=trace.task_id,
        split=split,
        graph_version=trace.graph_version,
        score=trace.score,
        outcome=trace.outcome,
        steps=trace.steps,
        tokens=trace.tokens,
        guidance_cache_hits=trace.guidance_cache_hits,
        enforced_blocks=trace.enforced_blocks,
        trace_id=trace_id,
    )


@router.get("/traces", response_model=TraceListResponse)
def get_traces(
    request: Request,
    task_id: str | None = None,
    version: int | None = None,
    split: str | None = None,
) -> TraceListResponse:
    state = request.app.state.evograph
    docs = state.store.list_traces(
        task_id=task_id,
        graph_version=version,
        split=split,
    )
    return TraceListResponse(traces=[_serialize_trace_doc(d) for d in docs])
