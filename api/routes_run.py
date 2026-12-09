"""POST /run and trace listing."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from api.deps import _load_tasks
from api.schemas import RunRequest, RunResponse, TraceListResponse
from env.world import World
from graph.schema import Trace
from harness.llm import RuleBasedModel
from harness.solver import run_episode

router = APIRouter(tags=["run"])


def _serialize_trace_doc(doc: dict[str, Any]) -> dict[str, Any]:
    out = dict(doc)
    if "_id" in out:
        out["trace_id"] = str(out.pop("_id"))
    return out


def _run_task_episode(
    state: Any,
    body: RunRequest,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> tuple[Trace, str | None, str]:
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

    def publish(event_type: str, payload: dict[str, Any]) -> None:
        state.events.publish(event_type, payload)
        if on_event is not None:
            on_event(event_type, payload)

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
        on_event=publish,
    )

    docs = state.store.list_traces(task_id=task_id, graph_version=graph.version)
    trace_id = str(docs[-1]["_id"]) if docs else None
    return trace, trace_id, split


def _run_response(trace: Trace, trace_id: str | None, split: str) -> RunResponse:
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


def _run_in_state(state: Any, body: RunRequest) -> RunResponse:
    trace, trace_id, split = _run_task_episode(state, body, on_event=None)
    return _run_response(trace, trace_id, split)


@router.post("/run", response_model=RunResponse)
async def post_run(body: RunRequest, request: Request) -> RunResponse:
    state = request.app.state.evograph
    try:
        return await asyncio.to_thread(_run_in_state, state, body)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/run/stream")
async def post_run_stream(body: RunRequest, request: Request) -> StreamingResponse:
    """NDJSON stream of step/block/score events, then a complete payload."""
    state = request.app.state.evograph
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def on_event(event_type: str, payload: dict[str, Any]) -> None:
        queue.put_nowait({"type": event_type, **payload})

    async def produce() -> None:
        try:
            trace, trace_id, split = await asyncio.to_thread(
                _run_task_episode, state, body, on_event
            )
            await queue.put(
                {
                    "type": "complete",
                    "run": _run_response(trace, trace_id, split).model_dump(),
                }
            )
        except HTTPException as exc:
            await queue.put({"type": "error", "detail": exc.detail})
        except Exception as exc:
            await queue.put({"type": "error", "detail": str(exc)})
        finally:
            await queue.put(None)

    async def generate():
        asyncio.create_task(produce())
        while True:
            msg = await queue.get()
            if msg is None:
                break
            yield json.dumps(msg) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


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