"""Atlas-backed guidance cache (PLAN §4 `guidance_cache`).

No in-memory production fallback — inject a fake/store in tests.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from graph.schema import TrajectoryStep
from graph.store import GraphStore

COLLECTION = "guidance_cache"
TRAJECTORY_WINDOW = 3


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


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


def make_query_hash(
    task: str,
    traj: Sequence[TrajectoryStep | Mapping[str, Any]],
) -> str:
    """sha256 over task + last ``w=3`` actions (tool, args, ok)."""
    window = list(traj)[-TRAJECTORY_WINDOW:]
    payload = {
        "task": task,
        "actions": [
            {
                "tool": _as_step(s).tool,
                "args": _as_step(s).args,
                "ok": _as_step(s).ok,
            }
            for s in window
        ],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class GuidanceCache:
    """Persist guidance text keyed by ``(graph_version, node_id, query_hash)``.

    Requires a :class:`GraphStore` (Atlas / mongomock). There is intentionally
    no silent in-memory backend for production.
    """

    def __init__(self, store: GraphStore) -> None:
        if store is None:
            raise ValueError(
                "GuidanceCache requires a GraphStore; no in-memory fallback"
            )
        self._store = store

    @property
    def store(self) -> GraphStore:
        return self._store

    def get(
        self, graph_version: int, node_id: str, query_hash: str
    ) -> str | None:
        doc = self._store.db[COLLECTION].find_one(
            {
                "graph_version": graph_version,
                "node_id": node_id,
                "query_hash": query_hash,
            }
        )
        if doc is None:
            return None
        return str(doc.get("text") or "")

    def set(
        self,
        graph_version: int,
        node_id: str,
        query_hash: str,
        text: str,
    ) -> None:
        self._store.db[COLLECTION].update_one(
            {
                "graph_version": graph_version,
                "node_id": node_id,
                "query_hash": query_hash,
            },
            {
                "$set": {
                    "graph_version": graph_version,
                    "node_id": node_id,
                    "query_hash": query_hash,
                    "text": text,
                    "created_at": _utcnow().isoformat(),
                }
            },
            upsert=True,
        )
