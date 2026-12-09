"""FastAPI application entry (PLAN §7)."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from api.deps import AppState, build_state
from api.events import EventManager
from api.routes_analytics import router as analytics_router
from api.routes_evolve import router as evolve_router
from api.routes_graph import router as graph_router
from api.routes_run import router as run_router
from api.routes_tasks import router as tasks_router


def _cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    return [o.strip() for o in raw.split(",") if o.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    offline = os.environ.get("EVOGRAPH_OFFLINE", "").lower() in {"1", "true", "yes"}
    memory_db = os.environ.get("EVOGRAPH_MEMORY_DB", "").lower() in {"1", "true", "yes"}
    app.state.evograph = build_state(offline=offline, memory_db=memory_db)
    app.state.events = app.state.evograph.events
    yield


def create_app(state: AppState | None = None) -> FastAPI:
    """Factory for tests: inject a pre-built ``AppState``."""
    app = FastAPI(title="EvoGraph", version="0.1.0", lifespan=None if state else lifespan)

    if state is not None:
        app.state.evograph = state
        app.state.events = state.events

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(run_router)
    app.include_router(graph_router)
    app.include_router(evolve_router)
    app.include_router(analytics_router)
    app.include_router(tasks_router)

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        state = request.app.state.evograph
        db = getattr(state.store, "db_path", None)
        out: dict[str, str] = {"status": "ok"}
        if db is not None:
            out["db"] = str(db)
        return out

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        events: EventManager = app.state.events
        queue: list[dict[str, Any]] = []

        def enqueue(msg: dict[str, Any]) -> None:
            queue.append(msg)

        events.subscribe(enqueue)
        import asyncio

        try:
            while True:
                while queue:
                    await websocket.send_text(json.dumps(queue.pop(0)))
                try:
                    msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.25)
                    if msg == "ping":
                        await websocket.send_text(json.dumps({"type": "pong"}))
                except asyncio.TimeoutError:
                    continue
                except WebSocketDisconnect:
                    break
        finally:
            events.unsubscribe(enqueue)

    return app


app = create_app()


def run_server() -> None:
    """CLI entry: ``evograph-api`` or ``python -m api.main``."""
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("api.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    run_server()
