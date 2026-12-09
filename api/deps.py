"""Dependency injection and runtime configuration."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from env.world import World
from graph.cache import GuidanceCache
from graph.schema import Graph
from graph.seed import build_g0
from graph.sqlite_db import resolve_evograph_db_path, resolve_tasks_fixture
from graph.store import GraphStore
from harness.llm import ModelClient, OpenRouterClient, RuleBasedModel
from harness.refiner import DeterministicRefiner, LLMRefiner, Refiner
from harness.solver import run_episode

FIXTURES = Path(__file__).resolve().parent.parent / "env" / "fixtures"


@dataclass
class AppState:
    store: GraphStore
    cache: GuidanceCache
    offline: bool
    events: Any  # EventManager — avoid circular import typing
    _solver_factory: Any = field(repr=False)
    _guidance_factory: Any = field(repr=False)
    refiner: Refiner | None = None
    round_counter: int = 0

    def solver(self) -> ModelClient:
        return self._solver_factory()

    def guidance(self) -> ModelClient:
        return self._guidance_factory()

    def load_graph(self, version: int | None) -> Graph:
        if version is None:
            return self.store.load_live()
        return self.store.load_version(version)

    def resolve_task(self, task_id: str | None, prompt: str | None) -> str:
        if task_id:
            return task_id
        if not prompt:
            raise ValueError("task_id or prompt is required")
        tasks = _load_tasks()
        prompt_norm = prompt.strip().lower()
        for t in tasks:
            if str(t.get("prompt", "")).strip().lower() == prompt_norm:
                return str(t["id"])
        raise ValueError(f"no task matches prompt: {prompt[:80]}")

    def run_split(
        self,
        split: str,
        graph: Graph,
        *,
        round_id: int = 0,
        on_event: Any | None = None,
    ) -> list[Any]:
        traces = []
        for t in _load_tasks(split):
            model = self.solver()
            if isinstance(model, RuleBasedModel):
                model.bind_task(t)
            tr = run_episode(
                t["id"],
                graph,
                world=World(),
                model=model,
                guidance_model=self.guidance(),
                store=self.store,
                cache=self.cache,
                use_guidance=True,
                persist=True,
                round_id=round_id,
                on_event=on_event,
            )
            traces.append(tr)
        return traces


def _load_tasks(split: str | None = None) -> list[dict[str, Any]]:
    with resolve_tasks_fixture().open(encoding="utf-8") as f:
        tasks = json.load(f)
    if split is None:
        return list(tasks)
    return [t for t in tasks if t.get("split") == split]


def build_state(
    *,
    offline: bool = False,
    memory_db: bool = False,
    mongodb_uri: str | None = None,  # deprecated
    db_path: str | Path | None = None,
    events: Any | None = None,
) -> AppState:
    from api.events import EventManager

    if mongodb_uri:
        raise ValueError("MongoDB removed; set EVOGRAPH_DB or pass db_path=")

    resolved_path: Path | str | None = db_path or os.environ.get("EVOGRAPH_DB")
    if memory_db and resolved_path is None:
        resolved_path = Path(tempfile.mkdtemp(prefix="evograph-")) / "evograph.db"
    else:
        resolved_path = resolve_evograph_db_path(resolved_path)

    store = GraphStore(db_path=resolved_path)

    try:
        store.load_live()
    except Exception:
        store.seed(build_g0(), reset=True)

    cache = GuidanceCache(store)
    ev = events or EventManager()

    if offline:
        solver_factory = lambda: RuleBasedModel()  # noqa: E731
        guidance_factory = lambda: RuleBasedModel()  # noqa: E731
        refiner: Refiner | None = DeterministicRefiner()
    else:
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise ValueError(
                "OPENROUTER_API_KEY is required unless offline mode is enabled"
            )
        client = OpenRouterClient()
        solver_factory = lambda: client  # noqa: E731
        guidance_factory = lambda: client  # noqa: E731
        refiner = LLMRefiner(client)

    return AppState(
        store=store,
        cache=cache,
        offline=offline,
        events=ev,
        _solver_factory=solver_factory,
        _guidance_factory=guidance_factory,
        refiner=refiner,
    )