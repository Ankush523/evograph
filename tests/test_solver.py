"""Solver ReAct loop + LLM client (Task 4)."""

from __future__ import annotations

from typing import Any

import mongomock
import pytest

from env.world import World
from graph.cache import GuidanceCache
from graph.schema import Graph, Trace
from graph.seed import build_g0
from graph.store import GraphStore
from harness.llm import (
    ModelResponse,
    OpenRouterClient,
    RuleBasedModel,
    ToolCall,
    get_production_client,
    parse_tool_calls,
)
from harness.solver import DEFAULT_MAX_STEPS, SOLVER_SYSTEM_PROMPT, run_episode


# ---------------------------------------------------------------------------
# Locked prompts / config
# ---------------------------------------------------------------------------


def test_solver_system_prompt_is_locked() -> None:
    assert SOLVER_SYSTEM_PROMPT == (
        "You are an Acme support agent. Use tools. Follow HARNESS GUIDANCE. "
        "If you receive HARNESS_BLOCK, pick a different legal action. "
        "Call `finish` when done."
    )


def test_default_max_steps_is_12() -> None:
    assert DEFAULT_MAX_STEPS == 12


# ---------------------------------------------------------------------------
# Robust OpenAI tool-call parsing
# ---------------------------------------------------------------------------


def test_parse_tool_calls_from_openai_message_object() -> None:
    class Fn:
        name = "lookup_order"
        arguments = '{"order_id": "ORD-1"}'

    class Tc:
        id = "call_1"
        function = Fn()
        type = "function"

    class Msg:
        content = None
        tool_calls = [Tc()]

    class Choice:
        message = Msg()

    class Usage:
        total_tokens = 42

    class Resp:
        choices = [Choice()]
        usage = Usage()

    calls = parse_tool_calls(Resp())
    assert len(calls) == 1
    assert calls[0].name == "lookup_order"
    assert calls[0].arguments == {"order_id": "ORD-1"}
    assert calls[0].id == "call_1"


def test_parse_tool_calls_from_dict_response() -> None:
    raw = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {
                                "name": "finish",
                                "arguments": '{"summary": "done"}',
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {"total_tokens": 9},
    }
    calls = parse_tool_calls(raw)
    assert calls[0].name == "finish"
    assert calls[0].arguments["summary"] == "done"


def test_parse_tool_calls_handles_already_parsed_arguments() -> None:
    raw = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "c3",
                            "function": {
                                "name": "add_note",
                                "arguments": {"text": "hi"},
                            },
                        }
                    ]
                }
            }
        ]
    }
    calls = parse_tool_calls(raw)
    assert calls[0].arguments == {"text": "hi"}


def test_parse_tool_calls_malformed_json_args_yield_empty_dict() -> None:
    raw = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "c4",
                            "function": {
                                "name": "lookup_order",
                                "arguments": "{not-json",
                            },
                        }
                    ]
                }
            }
        ]
    }
    calls = parse_tool_calls(raw)
    assert calls[0].name == "lookup_order"
    assert calls[0].arguments == {}


def test_parse_tool_calls_empty_when_no_tools() -> None:
    raw = {"choices": [{"message": {"content": "thinking...", "tool_calls": None}}]}
    assert parse_tool_calls(raw) == []


# ---------------------------------------------------------------------------
# Production client vs RuleBased demo fallback
# ---------------------------------------------------------------------------


def test_openrouter_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouterClient()


def test_get_production_client_does_not_silently_use_rule_based(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        get_production_client()


def test_openrouter_uses_temperature_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "google/gemini-2.5-flash")
    client = OpenRouterClient()
    assert client.temperature == 0
    assert client.model == "google/gemini-2.5-flash"


def test_rule_based_model_is_explicit_demo_fallback() -> None:
    model = RuleBasedModel()
    assert model.is_demo_fallback is True
    # Docstring / class marker must make the role obvious
    assert "demo" in (RuleBasedModel.__doc__ or "").lower() or "fallback" in (
        RuleBasedModel.__doc__ or ""
    ).lower()


# ---------------------------------------------------------------------------
# run_episode
# ---------------------------------------------------------------------------


@pytest.fixture()
def store() -> GraphStore:
    return GraphStore(db=mongomock.MongoClient().db)


def _enforced_g0() -> Graph:
    g0 = build_g0()
    edges = []
    for e in g0.edges:
        enforce = (
            (e.relation == "NEEDS" and e.to_id == "verify_identity")
            or (
                e.relation == "ALLOWS"
                and e.from_id == "verify_identity"
                and e.to_id in {"issue_refund", "get_file", "cancel_order"}
            )
        )
        pitfalls = (
            "Do not issue_refund or get_file before verify_identity succeeds"
            if enforce
            else e.pitfalls
        )
        edges.append(
            e.model_copy(update={"enforced": enforce, "pitfalls": pitfalls})
        )
    return Graph(version=0, nodes=list(g0.nodes), edges=edges)


class ScriptedModel:
    """Injectable model that returns a fixed sequence of tool calls."""

    is_demo_fallback = False

    def __init__(self, actions: list[tuple[str, dict[str, Any]]]) -> None:
        self._actions = list(actions)
        self.calls = 0
        self.messages_seen: list[Any] = []

    def complete(
        self,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        self.calls += 1
        self.messages_seen.append(messages)
        if not self._actions:
            return ModelResponse(
                content=None,
                tool_calls=[
                    ToolCall(id=f"f{self.calls}", name="finish", arguments={"summary": "fallback"})
                ],
                tokens=5,
            )
        name, args = self._actions.pop(0)
        return ModelResponse(
            content=None,
            tool_calls=[ToolCall(id=f"c{self.calls}", name=name, arguments=args)],
            tokens=7,
        )


def test_run_episode_returns_trace_and_persists(store: GraphStore) -> None:
    graph = build_g0()
    store.seed(graph)
    world = World()
    model = ScriptedModel(
        [
            ("lookup_order", {"order_id": "ORD-5000"}),
            (
                "verify_identity",
                {"customer_id": "C-008", "email_code": "H8I9"},
            ),
            ("issue_refund", {"order_id": "ORD-5000", "amount": 9.99}),
            ("finish", {"summary": "Refunded ORD-5000"}),
        ]
    )
    cache = GuidanceCache(store)
    guidance_model = ScriptedModel([])  # unused when guidance text comes from Counting-like

    # Use a simple guidance model that returns short text
    class GModel:
        is_demo_fallback = False

        def complete(self, messages, tools=None, **kwargs):
            return ModelResponse(content="Goal: refund. Next: lookup. Pitfall: skip verify.", tool_calls=[], tokens=3)

    trace = run_episode(
        "test-refund-001",
        graph,
        world=world,
        model=model,
        guidance_model=GModel(),
        store=store,
        cache=cache,
        use_guidance=True,
    )
    assert isinstance(trace, Trace)
    assert trace.task_id == "test-refund-001"
    assert trace.split == "test"
    assert trace.graph_version == 0
    assert trace.score == 1.0
    assert trace.outcome == "success"
    assert trace.steps >= 4
    assert any(a.get("tool") == "finish" for a in trace.actions)
    assert trace.tokens > 0
    listed = store.list_traces(split="test", as_models=True)
    assert len(listed) == 1
    assert listed[0].score == 1.0
    assert listed[0].messages  # conversation persisted


def test_run_episode_enforces_before_world_step(store: GraphStore) -> None:
    graph = _enforced_g0()
    store.seed(graph, reset=True)

    class GModel:
        def complete(self, messages, tools=None, **kwargs):
            return ModelResponse(content="short", tool_calls=[], tokens=1)

    world = World()
    model = ScriptedModel(
        [
            ("issue_refund", {"order_id": "ORD-5000", "amount": 9.99}),
            ("lookup_order", {"order_id": "ORD-5000"}),
            (
                "verify_identity",
                {"customer_id": "C-008", "email_code": "H8I9"},
            ),
            ("issue_refund", {"order_id": "ORD-5000", "amount": 9.99}),
            ("finish", {"summary": "done"}),
        ]
    )
    trace = run_episode(
        "test-refund-001",
        graph,
        world=world,
        model=model,
        guidance_model=GModel(),
        store=store,
        cache=GuidanceCache(store),
        use_guidance=True,
    )
    assert trace.enforced_blocks >= 1
    block_obs = [
        a for a in trace.actions if str(a.get("observation", "")).startswith("HARNESS_BLOCK")
    ]
    assert block_obs
    assert block_obs[0].get("ok") is False
    # First refund was blocked; later refund after verify succeeds
    assert world.get_order("ORD-5000").get("refunded") is True
    assert trace.score == 1.0


def test_run_episode_updates_node_after_successful_tool(store: GraphStore) -> None:
    graph = build_g0()
    store.seed(graph, reset=True)
    model = ScriptedModel(
        [
            ("lookup_order", {"order_id": "ORD-0881"}),
            ("finish", {"summary": "status checked"}),
        ]
    )

    class GModel:
        def complete(self, messages, tools=None, **kwargs):
            return ModelResponse(content="short", tool_calls=[], tokens=1)

    trace = run_episode(
        "test-status-001",
        graph,
        world=World(),
        model=model,
        guidance_model=GModel(),
        store=store,
        cache=GuidanceCache(store),
        use_guidance=True,
    )
    lookup_action = next(a for a in trace.actions if a.get("tool") == "lookup_order")
    assert lookup_action.get("node") == "lookup_order"
    assert lookup_action.get("ok") is True


def test_run_episode_respects_max_steps(store: GraphStore) -> None:
    graph = build_g0()
    store.seed(graph, reset=True)
    # Model keeps adding notes forever
    class LoopModel:
        def complete(self, messages, tools=None, **kwargs):
            return ModelResponse(
                content=None,
                tool_calls=[
                    ToolCall(id="x", name="add_note", arguments={"text": "loop"})
                ],
                tokens=1,
            )

    class GModel:
        def complete(self, messages, tools=None, **kwargs):
            return ModelResponse(content="x", tool_calls=[], tokens=1)

    trace = run_episode(
        "test-status-001",
        graph,
        world=World(),
        model=LoopModel(),
        guidance_model=GModel(),
        store=store,
        cache=GuidanceCache(store),
        use_guidance=False,
        max_steps=3,
    )
    assert trace.steps == 3
    assert trace.outcome in {"failed_goal", "policy_violation", "success"}


def test_run_episode_without_guidance_skips_guidance_llm(store: GraphStore) -> None:
    graph = build_g0()
    store.seed(graph, reset=True)

    class GModel:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, messages, tools=None, **kwargs):
            self.calls += 1
            return ModelResponse(content="should not run", tool_calls=[], tokens=1)

    gmodel = GModel()
    model = ScriptedModel(
        [
            ("lookup_order", {"order_id": "ORD-0881"}),
            ("finish", {"summary": "ok"}),
        ]
    )
    trace = run_episode(
        "test-status-001",
        graph,
        world=World(),
        model=model,
        guidance_model=gmodel,
        store=store,
        cache=GuidanceCache(store),
        use_guidance=False,
    )
    assert gmodel.calls == 0
    assert trace.guidance_cache_hits == 0
    assert trace.score == 1.0


def test_run_episode_counts_guidance_cache_hits(store: GraphStore) -> None:
    graph = build_g0()
    store.seed(graph, reset=True)

    class GModel:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, messages, tools=None, **kwargs):
            self.calls += 1
            return ModelResponse(
                content="Goal: status. Next: lookup_order. Pitfall: wrong id.",
                tool_calls=[],
                tokens=2,
            )

    gmodel = GModel()
    # Two lookups at Start with empty traj window → same cache key if we reset node?
    # Actually after first lookup node becomes lookup_order. Force same situation by
    # using notes that don't change localization away from a stable node — or run
    # two episodes.
    model1 = ScriptedModel(
        [
            ("lookup_order", {"order_id": "ORD-0881"}),
            ("finish", {"summary": "ok"}),
        ]
    )
    t1 = run_episode(
        "test-status-001",
        graph,
        world=World(),
        model=model1,
        guidance_model=gmodel,
        store=store,
        cache=GuidanceCache(store),
        use_guidance=True,
    )
    model2 = ScriptedModel(
        [
            ("lookup_order", {"order_id": "ORD-0881"}),
            ("finish", {"summary": "ok"}),
        ]
    )
    t2 = run_episode(
        "test-status-001",
        graph,
        world=World(),
        model=model2,
        guidance_model=gmodel,
        store=store,
        cache=GuidanceCache(store),
        use_guidance=True,
    )
    # Second episode should hit cache for the shared Start+empty and maybe lookup steps
    assert t2.guidance_cache_hits >= 1
    assert gmodel.calls < (t1.steps + t2.steps)


def test_rule_based_model_can_finish_status_task(store: GraphStore) -> None:
    graph = build_g0()
    store.seed(graph, reset=True)
    model = RuleBasedModel()
    assert model.is_demo_fallback is True

    class GModel:
        def complete(self, messages, tools=None, **kwargs):
            return ModelResponse(content="short", tool_calls=[], tokens=1)

    trace = run_episode(
        "test-status-001",
        graph,
        world=World(),
        model=model,
        guidance_model=GModel(),
        store=store,
        cache=GuidanceCache(store),
        use_guidance=False,
    )
    assert trace.score == 1.0
    assert trace.outcome == "success"


def test_blocked_step_does_not_update_node_to_blocked_tool(store: GraphStore) -> None:
    graph = _enforced_g0()
    store.seed(graph, reset=True)
    model = ScriptedModel(
        [
            ("issue_refund", {"order_id": "ORD-5000", "amount": 9.99}),
            ("finish", {"summary": "gave up"}),
        ]
    )

    class GModel:
        def complete(self, messages, tools=None, **kwargs):
            return ModelResponse(content="x", tool_calls=[], tokens=1)

    trace = run_episode(
        "test-refund-001",
        graph,
        world=World(),
        model=model,
        guidance_model=GModel(),
        store=store,
        cache=GuidanceCache(store),
        use_guidance=False,
    )
    block = next(
        a for a in trace.actions if str(a.get("observation", "")).startswith("HARNESS_BLOCK")
    )
    # Node stays at Start (or prior), not issue_refund
    assert block.get("node") is None
    assert block.get("ok") is False


def test_blocked_tool_never_invokes_world_step(store: GraphStore) -> None:
    graph = _enforced_g0()
    store.seed(graph, reset=True)
    world = World()
    invoked: list[str] = []
    original_step = world.step

    def wrapped_step(tool: str, args: dict[str, Any] | None = None):
        invoked.append(tool)
        return original_step(tool, args)

    world.step = wrapped_step  # type: ignore[method-assign]
    model = ScriptedModel(
        [
            ("issue_refund", {"order_id": "ORD-5000", "amount": 9.99}),
            ("finish", {"summary": "gave up"}),
        ]
    )

    class GModel:
        def complete(self, messages, tools=None, **kwargs):
            return ModelResponse(content="x", tool_calls=[], tokens=1)

    run_episode(
        "test-refund-001",
        graph,
        world=world,
        model=model,
        guidance_model=GModel(),
        store=store,
        cache=GuidanceCache(store),
        use_guidance=False,
    )
    assert "issue_refund" not in invoked
    assert "finish" in invoked


def test_failed_world_tool_leaves_node_none_and_does_not_reanchor(
    store: GraphStore,
) -> None:
    graph = build_g0()
    store.seed(graph, reset=True)
    guidance_nodes: list[str] = []

    class GModel:
        def complete(self, messages, tools=None, **kwargs):
            blob = " ".join(
                (m["content"] if isinstance(m, dict) else getattr(m, "content", None))
                or ""
                for m in messages
            )
            # get_guidance user message: "Current node: {id}"
            for token in blob.split():
                pass
            if "Current node:" in blob:
                after = blob.split("Current node:", 1)[1].split()[0]
                guidance_nodes.append(after)
            return ModelResponse(content="short", tool_calls=[], tokens=1)

    model = ScriptedModel(
        [
            ("lookup_order", {"order_id": "ORD-5000"}),
            (
                "verify_identity",
                {"customer_id": "C-008", "email_code": "WRONG"},
            ),
            (
                "verify_identity",
                {"customer_id": "C-008", "email_code": "H8I9"},
            ),
            ("finish", {"summary": "stopped"}),
        ]
    )
    trace = run_episode(
        "test-refund-001",
        graph,
        world=World(),
        model=model,
        guidance_model=GModel(),
        store=store,
        cache=GuidanceCache(store),
        use_guidance=True,
    )
    failed = next(a for a in trace.actions if a.get("tool") == "verify_identity" and not a.get("ok"))
    assert failed.get("node") is None
    lookup = next(a for a in trace.actions if a.get("tool") == "lookup_order")
    assert lookup.get("node") == "lookup_order"
    # After the failed verify, next localization must still be lookup_order
    assert len(guidance_nodes) >= 3
    assert guidance_nodes[0] == "Start"
    assert guidance_nodes[1] == "lookup_order"
    assert guidance_nodes[2] == "lookup_order"
    assert "verify_identity" not in guidance_nodes[:3]


def test_after_block_next_guidance_stays_on_last_successful_node(
    store: GraphStore,
) -> None:
    graph = _enforced_g0()
    store.seed(graph, reset=True)
    guidance_nodes: list[str] = []

    class GModel:
        def complete(self, messages, tools=None, **kwargs):
            blob = " ".join(
                (m["content"] if isinstance(m, dict) else getattr(m, "content", None))
                or ""
                for m in messages
            )
            if "Current node:" in blob:
                after = blob.split("Current node:", 1)[1].split()[0]
                guidance_nodes.append(after)
            return ModelResponse(content="short", tool_calls=[], tokens=1)

    model = ScriptedModel(
        [
            ("lookup_order", {"order_id": "ORD-5000"}),
            ("issue_refund", {"order_id": "ORD-5000", "amount": 9.99}),
            ("finish", {"summary": "gave up"}),
        ]
    )
    trace = run_episode(
        "test-refund-001",
        graph,
        world=World(),
        model=model,
        guidance_model=GModel(),
        store=store,
        cache=GuidanceCache(store),
        use_guidance=True,
    )
    assert trace.enforced_blocks >= 1
    # Start → lookup_order → still lookup_order (not issue_refund) → finish
    assert guidance_nodes[0] == "Start"
    assert guidance_nodes[1] == "lookup_order"
    assert guidance_nodes[2] == "lookup_order"
