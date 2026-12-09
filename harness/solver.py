"""ReAct solver harness: localize → guide → enforce → step (PLAN §5.1)."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from env.tools import TOOL_SCHEMAS
from env.world import World
from graph.cache import TRAJECTORY_WINDOW, GuidanceCache
from graph.enforce import is_enforced_illegal
from graph.localize import localize
from graph.schema import Action, Graph, Trace, TrajectoryStep
from graph.store import GraphStore
from harness.guidance import get_guidance
from harness.llm import ModelClient, ModelMessage, ModelResponse, RuleBasedModel

# Locked solver prompt (PLAN §9)
SOLVER_SYSTEM_PROMPT = (
    "You are an Acme support agent. Use tools. Follow HARNESS GUIDANCE. "
    "If you receive HARNESS_BLOCK, pick a different legal action. "
    "Call `finish` when done."
)

DEFAULT_MAX_STEPS = int(os.environ.get("MAX_STEPS", "12"))


def match_node(action: Action | Mapping[str, Any], graph: Graph) -> str | None:
    tool = action.tool if isinstance(action, Action) else str(action.get("tool", ""))
    for node in graph.nodes:
        if node.tool_name == tool or node.id == tool:
            return node.id
    return None


def _outcome_from_world(world: World, score: float) -> str:
    hard = getattr(world, "_hard_violations", None) or []
    if hard:
        return "policy_violation"
    if score > 0.0 and world._goal_met():  # noqa: SLF001 — scoring law lives on World
        return "success"
    return "failed_goal"


def _tool_schemas_for_solver() -> list[dict[str, Any]]:
    return list(TOOL_SCHEMAS)


def run_episode(
    task: str | dict[str, Any],
    graph: Graph,
    *,
    world: World | None = None,
    model: ModelClient | None = None,
    guidance_model: ModelClient | None = None,
    store: GraphStore | None = None,
    cache: GuidanceCache | None = None,
    use_guidance: bool = True,
    max_steps: int | None = None,
    embedder: Any | None = None,
    persist: bool = True,
    round_id: int = 0,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> Trace:
    """Run one ReAct episode; return (and optionally persist) a :class:`Trace`.

    ``task`` may be a task_id string or a task dict with ``id`` / ``prompt``.
    External LLM calls never happen unless an injectable ``model`` /
    ``guidance_model`` performs them — tests inject fakes.
    """
    if model is None:
        raise ValueError(
            "model client is required; inject OpenRouterClient or RuleBasedModel"
        )
    if use_guidance and cache is None:
        raise ValueError("cache is required when use_guidance=True")
    if persist and store is None:
        raise ValueError("store is required when persist=True")

    world = world or World()
    limit = DEFAULT_MAX_STEPS if max_steps is None else max_steps
    g_model = guidance_model if guidance_model is not None else model

    if isinstance(task, str):
        task_id = task
        reset_info = world.reset(task_id)
        task_prompt = str(reset_info["prompt"])
        split = str(reset_info["split"])
        task_dict = {
            "id": task_id,
            "prompt": task_prompt,
            "split": split,
            "identity": reset_info.get("identity") or {},
            "goal": world._task.get("goal") if world._task else {},  # noqa: SLF001
        }
    else:
        task_dict = dict(task)
        task_id = str(task_dict["id"])
        reset_info = world.reset(task_id)
        task_prompt = str(task_dict.get("prompt") or reset_info["prompt"])
        split = str(task_dict.get("split") or reset_info["split"])

    if isinstance(model, RuleBasedModel):
        model.bind_task(task_dict if task_dict.get("goal") else {
            **task_dict,
            "goal": (world._task or {}).get("goal", {}),  # noqa: SLF001
            "identity": (world._task or {}).get("identity", {}),  # noqa: SLF001
        })
        model.bind_graph(graph)

    traj: list[TrajectoryStep] = []
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SOLVER_SYSTEM_PROMPT},
        {"role": "user", "content": task_prompt},
    ]
    tokens = 0
    cache_hits = 0
    blocks = 0
    done = False
    steps = 0

    while not done and steps < limit:
        loc = localize(
            graph,
            task_prompt,
            traj,
            embedder=embedder,
            store=store,
        )
        node_id = loc.node_id
        guidance_text = ""
        if use_guidance:
            assert cache is not None
            gres = get_guidance(
                graph_version=graph.version,
                node_id=node_id,
                subgraph=loc.subgraph,
                task=task_prompt,
                traj=traj[-TRAJECTORY_WINDOW:],
                cache=cache,
                model=g_model,
            )
            guidance_text = gres.text
            tokens += gres.tokens
            if gres.cache_hit:
                cache_hits += 1

        # Solver turn
        turn_messages: list[dict[str, Any]] = list(messages)
        if guidance_text:
            turn_messages = [
                *messages[:1],
                {
                    "role": "system",
                    "content": f"HARNESS GUIDANCE:\n{guidance_text}",
                },
                *messages[1:],
            ]
        response: ModelResponse = model.complete(
            turn_messages,
            tools=_tool_schemas_for_solver(),
        )
        tokens += int(response.tokens or 0)

        if not response.tool_calls:
            # No tool call — treat as finish with content summary
            action = Action(tool="finish", args={"summary": response.content or ""})
            tool_call_id = f"step_{steps}"
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": response.content,
            }
        else:
            tc = response.tool_calls[0]
            action = Action(tool=tc.name, args=dict(tc.arguments or {}))
            tool_call_id = tc.id or f"step_{steps}"
            assistant_msg = {
                "role": "assistant",
                "content": response.content,
                "tool_calls": [
                    {
                        "id": tool_call_id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments or {}),
                        },
                    }
                ],
            }
        messages.append(assistant_msg)

        block = is_enforced_illegal(graph, traj, action)
        if block is not None:
            blocks += 1
            obs = block.text
            if not obs.startswith("HARNESS_BLOCK"):
                obs = f"HARNESS_BLOCK: {obs}"
            step = TrajectoryStep(
                tool=action.tool,
                args=action.args,
                observation=obs,
                ok=False,
                node=None,  # do not advance on block
                t=steps + 1,
            )
            traj.append(step)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "name": action.tool,
                    "content": obs,
                }
            )
            steps += 1
            if on_event is not None:
                on_event(
                    "block",
                    {
                        "t": step.t,
                        "tool": action.tool,
                        "node": None,
                        "observation": obs,
                    },
                )
            continue

        result = world.step(action.tool, action.args)
        obs = str(result.get("observation") or result.get("error") or "")
        ok = bool(result.get("ok"))
        done = bool(result.get("done"))
        matched = match_node(action, graph) if ok else None
        step = TrajectoryStep(
            tool=action.tool,
            args=action.args,
            observation=obs,
            ok=ok,
            node=matched,
            t=steps + 1,
        )
        traj.append(step)
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": action.tool,
                "content": obs,
            }
        )
        steps += 1
        if on_event is not None:
            on_event(
                "step",
                {
                    "t": step.t,
                    "tool": action.tool,
                    "node": matched,
                    "ok": ok,
                    "observation": obs[:500],
                },
            )

    score = world.score()
    outcome = _outcome_from_world(world, score)
    actions_docs = [
        {
            "t": s.t,
            "node": s.node,
            "tool": s.tool,
            "args": s.args,
            "ok": s.ok,
            "observation": s.observation,
        }
        for s in traj
    ]
    trace = Trace(
        split=split,  # type: ignore[arg-type]
        task_id=task_id,
        graph_version=graph.version,
        round=round_id,
        score=score,
        steps=steps,
        tokens=tokens,
        guidance_cache_hits=cache_hits,
        enforced_blocks=blocks,
        messages=messages,
        actions=actions_docs,
        outcome=outcome,  # type: ignore[arg-type]
    )
    if persist:
        assert store is not None
        store.persist_trace(trace)
    if on_event is not None:
        on_event(
            "score",
            {
                "task_id": task_id,
                "score": score,
                "outcome": outcome,
                "steps": steps,
                "tokens": tokens,
                "enforced_blocks": blocks,
            },
        )
    return trace
