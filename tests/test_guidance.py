"""Guidance LLM + Atlas-backed cache (Task 4)."""

from __future__ import annotations

from typing import Any

import mongomock
import pytest

from graph.cache import GuidanceCache, make_query_hash
from graph.schema import Edge, Graph, Node, TrajectoryStep
from graph.store import GraphStore
from harness.guidance import (
    GUIDANCE_SYSTEM_PROMPT,
    MAX_GUIDANCE_WORDS,
    GuidanceResult,
    get_guidance,
)
from harness.llm import ModelResponse


# ---------------------------------------------------------------------------
# Locked prompt (PLAN §9)
# ---------------------------------------------------------------------------


def test_guidance_system_prompt_is_locked() -> None:
    assert GUIDANCE_SYSTEM_PROMPT == (
        "Given user task, last 3 steps, and this subgraph JSON, write ≤120 words: "
        "current goal, next legal moves, one pitfall. No tool-call syntax."
    )


def test_max_guidance_words_is_120() -> None:
    assert MAX_GUIDANCE_WORDS == 120


# ---------------------------------------------------------------------------
# query_hash
# ---------------------------------------------------------------------------


def test_query_hash_includes_task_and_last_three_actions() -> None:
    steps = [
        TrajectoryStep(tool="lookup_order", args={"order_id": "ORD-1"}, ok=True),
        TrajectoryStep(tool="verify_identity", args={"customer_id": "C-1"}, ok=True),
        TrajectoryStep(tool="issue_refund", args={"order_id": "ORD-1"}, ok=True),
    ]
    h1 = make_query_hash("task-a", steps)
    h2 = make_query_hash("task-a", steps)
    assert h1 == h2
    assert len(h1) == 64  # sha256 hex

    # Different task → different hash
    assert make_query_hash("task-b", steps) != h1

    # Only last 3 actions matter
    longer = [
        TrajectoryStep(tool="add_note", args={"text": "x"}, ok=True),
        *steps,
    ]
    assert make_query_hash("task-a", longer) == h1

    # Different last action → different hash
    alt = list(steps)
    alt[-1] = TrajectoryStep(tool="finish", args={"summary": "done"}, ok=True)
    assert make_query_hash("task-a", alt) != h1


def test_query_hash_accepts_plain_dicts() -> None:
    h = make_query_hash(
        "t",
        [{"tool": "lookup_order", "args": {"order_id": "O"}, "ok": True}],
    )
    assert isinstance(h, str) and len(h) == 64


def test_query_hash_includes_failed_and_blocked_actions() -> None:
    """Cache key still uses last w=3 actions including failures (not dropped)."""
    success = [
        TrajectoryStep(tool="lookup_order", args={"order_id": "O"}, ok=True),
    ]
    with_block = success + [
        TrajectoryStep(
            tool="issue_refund",
            args={"order_id": "O", "amount": 1},
            ok=False,
        )
    ]
    assert make_query_hash("task", success) != make_query_hash("task", with_block)
    assert make_query_hash("task", with_block) == make_query_hash("task", with_block)


# ---------------------------------------------------------------------------
# GuidanceCache — Atlas-backed, no in-memory production fallback
# ---------------------------------------------------------------------------


@pytest.fixture()
def store() -> GraphStore:
    return GraphStore(db=mongomock.MongoClient().db)


def test_guidance_cache_requires_store() -> None:
    with pytest.raises((TypeError, ValueError)):
        GuidanceCache(store=None)  # type: ignore[arg-type]


def test_guidance_cache_get_miss_then_set_hit(store: GraphStore) -> None:
    cache = GuidanceCache(store)
    assert cache.get(0, "verify_identity", "abc") is None
    cache.set(0, "verify_identity", "abc", "Stay at verify; next: refund.")
    assert cache.get(0, "verify_identity", "abc") == "Stay at verify; next: refund."


def test_guidance_cache_keys_are_version_node_and_hash(store: GraphStore) -> None:
    cache = GuidanceCache(store)
    cache.set(0, "Start", "h1", "text-a")
    assert cache.get(1, "Start", "h1") is None
    assert cache.get(0, "lookup_order", "h1") is None
    assert cache.get(0, "Start", "h2") is None
    assert cache.get(0, "Start", "h1") == "text-a"


def test_guidance_cache_persists_in_guidance_cache_collection(store: GraphStore) -> None:
    cache = GuidanceCache(store)
    cache.set(3, "verify_identity", "deadbeef", "hello")
    doc = store.db["guidance_cache"].find_one(
        {
            "graph_version": 3,
            "node_id": "verify_identity",
            "query_hash": "deadbeef",
        }
    )
    assert doc is not None
    assert doc["text"] == "hello"


# ---------------------------------------------------------------------------
# get_guidance: cache skip + word cap
# ---------------------------------------------------------------------------


class CountingModel:
    """Injectable model that records calls; never hits the network."""

    def __init__(self, text: str = "Current goal: refund. Next: verify. Pitfall: skip auth.") -> None:
        self.calls = 0
        self.text = text
        self.last_messages: list[Any] = []

    def complete(
        self,
        messages: list[ModelMessage] | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        self.calls += 1
        self.last_messages = list(messages)
        return ModelResponse(content=self.text, tool_calls=[], tokens=11)


def _tiny_subgraph() -> Graph:
    return Graph(
        version=0,
        nodes=[
            Node(id="Start", kind="status", label="Start"),
            Node(
                id="lookup_order",
                kind="tool",
                label="Lookup order",
                tool_name="lookup_order",
            ),
        ],
        edges=[
            Edge(
                id="e1",
                from_id="Start",
                relation="LOOKS_UP",
                to_id="lookup_order",
            )
        ],
    )


def test_get_guidance_skips_llm_on_cache_hit(store: GraphStore) -> None:
    cache = GuidanceCache(store)
    model = CountingModel()
    steps = [TrajectoryStep(tool="lookup_order", args={}, ok=True)]
    qh = make_query_hash("Refund ORD-1", steps)
    cache.set(0, "lookup_order", qh, "cached guidance text")

    result = get_guidance(
        graph_version=0,
        node_id="lookup_order",
        subgraph=_tiny_subgraph(),
        task="Refund ORD-1",
        traj=steps,
        cache=cache,
        model=model,
    )
    assert isinstance(result, GuidanceResult)
    assert result.text == "cached guidance text"
    assert result.cache_hit is True
    assert model.calls == 0


def test_get_guidance_calls_llm_on_miss_and_stores(store: GraphStore) -> None:
    cache = GuidanceCache(store)
    model = CountingModel("Goal: help. Next: lookup_order. Pitfall: wrong id.")
    steps: list[TrajectoryStep] = []

    result = get_guidance(
        graph_version=0,
        node_id="Start",
        subgraph=_tiny_subgraph(),
        task="Refund ORD-1",
        traj=steps,
        cache=cache,
        model=model,
    )
    assert result.cache_hit is False
    assert model.calls == 1
    assert "lookup_order" in result.text or "Goal" in result.text
    # Second call hits cache
    result2 = get_guidance(
        graph_version=0,
        node_id="Start",
        subgraph=_tiny_subgraph(),
        task="Refund ORD-1",
        traj=steps,
        cache=cache,
        model=model,
    )
    assert result2.cache_hit is True
    assert model.calls == 1
    assert result2.text == result.text


def test_get_guidance_truncates_to_120_words(store: GraphStore) -> None:
    cache = GuidanceCache(store)
    long = " ".join(f"word{i}" for i in range(200))
    model = CountingModel(long)
    result = get_guidance(
        graph_version=0,
        node_id="Start",
        subgraph=_tiny_subgraph(),
        task="t",
        traj=[],
        cache=cache,
        model=model,
    )
    assert len(result.text.split()) <= 120


def test_get_guidance_uses_locked_system_prompt(store: GraphStore) -> None:
    cache = GuidanceCache(store)
    model = CountingModel("ok")
    get_guidance(
        graph_version=0,
        node_id="Start",
        subgraph=_tiny_subgraph(),
        task="t",
        traj=[],
        cache=cache,
        model=model,
    )
    roles = [
        m["role"] if isinstance(m, dict) else m.role for m in model.last_messages
    ]
    contents = [
        m["content"] if isinstance(m, dict) else m.content for m in model.last_messages
    ]
    assert "system" in roles
    assert GUIDANCE_SYSTEM_PROMPT in contents


def test_get_guidance_window_is_last_three_actions(store: GraphStore) -> None:
    cache = GuidanceCache(store)
    model = CountingModel("short")
    steps = [
        TrajectoryStep(tool=f"t{i}", args={}, ok=True) for i in range(5)
    ]
    # Hashes for full traj vs last-3-only must match for cache keying
    from graph.cache import make_query_hash as mq

    assert mq("task", steps) == mq("task", steps[-3:])

    get_guidance(
        graph_version=0,
        node_id="Start",
        subgraph=_tiny_subgraph(),
        task="task",
        traj=steps,
        cache=cache,
        model=model,
    )
    # User message should mention only recent steps (not all five)
    user_blob = " ".join(
        (m["content"] if isinstance(m, dict) else m.content) or ""
        for m in model.last_messages
        if (m["role"] if isinstance(m, dict) else m.role) == "user"
    )
    assert "t4" in user_blob or "t2" in user_blob
