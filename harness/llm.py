"""Shared OpenRouter / OpenAI-compatible model client (Task 4)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = ""


@dataclass
class ModelMessage:
    role: str
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None


@dataclass
class ModelResponse:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens: int = 0
    raw: Any = None


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def _tool_call_from_obj(obj: Any) -> ToolCall | None:
    if obj is None:
        return None
    if isinstance(obj, ToolCall):
        return obj
    if isinstance(obj, dict):
        fn = obj.get("function") or {}
        name = fn.get("name") or obj.get("name") or ""
        args = _parse_arguments(fn.get("arguments", obj.get("arguments")))
        return ToolCall(name=str(name), arguments=args, id=str(obj.get("id") or ""))
    # OpenAI SDK object
    fn = getattr(obj, "function", None)
    if fn is not None:
        name = getattr(fn, "name", "") or ""
        args = _parse_arguments(getattr(fn, "arguments", None))
        return ToolCall(
            name=str(name),
            arguments=args,
            id=str(getattr(obj, "id", "") or ""),
        )
    name = getattr(obj, "name", None)
    if name:
        return ToolCall(
            name=str(name),
            arguments=_parse_arguments(getattr(obj, "arguments", None)),
            id=str(getattr(obj, "id", "") or ""),
        )
    return None


def parse_tool_calls(response: Any) -> list[ToolCall]:
    """Extract tool calls from OpenAI-compatible response objects or dicts."""
    if response is None:
        return []
    if isinstance(response, ModelResponse):
        return list(response.tool_calls)

    message: Any = None
    if isinstance(response, dict):
        choices = response.get("choices") or []
        if choices:
            message = choices[0].get("message") or choices[0]
    else:
        choices = getattr(response, "choices", None)
        if choices:
            first = choices[0]
            message = getattr(first, "message", None) or first

    if message is None:
        return []

    raw_calls = None
    if isinstance(message, dict):
        raw_calls = message.get("tool_calls")
    else:
        raw_calls = getattr(message, "tool_calls", None)

    if not raw_calls:
        return []

    out: list[ToolCall] = []
    for item in raw_calls:
        tc = _tool_call_from_obj(item)
        if tc is not None and tc.name:
            out.append(tc)
    return out


def tokens_from_response(response: Any) -> int:
    if response is None:
        return 0
    if isinstance(response, ModelResponse):
        return int(response.tokens or 0)
    if isinstance(response, dict):
        usage = response.get("usage") or {}
        return int(usage.get("total_tokens") or 0)
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0
    if isinstance(usage, dict):
        return int(usage.get("total_tokens") or 0)
    return int(getattr(usage, "total_tokens", 0) or 0)


def content_from_response(response: Any) -> str | None:
    if response is None:
        return None
    if isinstance(response, ModelResponse):
        return response.content
    message: Any = None
    if isinstance(response, dict):
        choices = response.get("choices") or []
        if choices:
            message = choices[0].get("message") or {}
            return message.get("content")
    else:
        choices = getattr(response, "choices", None)
        if choices:
            message = getattr(choices[0], "message", None)
            if message is not None:
                return getattr(message, "content", None)
    return None


@runtime_checkable
class ModelClient(Protocol):
    def complete(
        self,
        messages: list[ModelMessage] | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelResponse: ...


def _messages_to_openai(
    messages: list[ModelMessage] | list[dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m, ModelMessage):
            doc: dict[str, Any] = {"role": m.role}
            if m.content is not None:
                doc["content"] = m.content
            if m.tool_call_id is not None:
                doc["tool_call_id"] = m.tool_call_id
            if m.name is not None:
                doc["name"] = m.name
            if m.tool_calls:
                doc["tool_calls"] = [
                    {
                        "id": tc.id or f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for i, tc in enumerate(m.tool_calls)
                ]
            out.append(doc)
        else:
            out.append(dict(m))
    return out


def _tools_to_openai(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    converted: list[dict[str, Any]] = []
    for t in tools:
        if "type" in t and t.get("type") == "function":
            converted.append(t)
        else:
            converted.append(
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description") or "",
                        "parameters": t.get("parameters") or {"type": "object"},
                    },
                }
            )
    return converted


class OpenRouterClient:
    """Production OpenAI-compatible client pointed at OpenRouter.

    Requires ``OPENROUTER_API_KEY``. Temperature is fixed at ``0`` for scored runs.
    Does **not** fall back to :class:`RuleBasedModel` when the key is missing.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1",
        temperature: float = 0,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError(
                "OPENROUTER_API_KEY is required for OpenRouterClient; "
                "use RuleBasedModel(...,) explicitly for offline demo/tests"
            )
        self.api_key = key
        self.model = model or os.environ.get(
            "OPENROUTER_MODEL", "google/gemini-2.5-flash"
        )
        self.base_url = base_url
        self.temperature = temperature
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def complete(
        self,
        messages: list[ModelMessage] | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        client = self._get_client()
        kwargs_out: dict[str, Any] = {
            "model": self.model,
            "messages": _messages_to_openai(messages),
            "temperature": self.temperature,
        }
        oai_tools = _tools_to_openai(tools)
        if oai_tools:
            kwargs_out["tools"] = oai_tools
            kwargs_out["tool_choice"] = kwargs.get("tool_choice", "auto")
        raw = client.chat.completions.create(**kwargs_out)
        return ModelResponse(
            content=content_from_response(raw),
            tool_calls=parse_tool_calls(raw),
            tokens=tokens_from_response(raw),
            raw=raw,
        )


def get_production_client() -> OpenRouterClient:
    """Return the production OpenRouter client. Never silently uses RuleBasedModel."""
    return OpenRouterClient()


class RuleBasedModel:
    """Deterministic **demo/test fallback** solver — not a production stand-in.

    Explicitly opt in via ``--offline`` or by injecting this client in tests.
    Missing ``OPENROUTER_API_KEY`` must **not** auto-select this class.
    """

    is_demo_fallback = True

    def __init__(self, task: dict[str, Any] | None = None) -> None:
        self._task = task
        self._graph: Any | None = None
        self._step = 0

    def bind_task(self, task: dict[str, Any]) -> None:
        self._task = task
        self._step = 0

    def bind_graph(self, graph: Any) -> None:
        """Live procedural graph — enables verify-first policy when edges are enforced."""
        self._graph = graph

    def complete(
        self,
        messages: list[ModelMessage] | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        # Guidance calls pass tools=None and expect prose, not tool calls.
        if not tools:
            task = self._task or _infer_task_from_messages(messages)
            gtype = (task.get("goal") or {}).get("type", "task")
            text = (
                f"Current goal: complete {gtype}. "
                f"Next legal moves: follow lookup → verify_identity → action → finish. "
                f"Pitfall: do not touch money or files before verify_identity succeeds."
            )
            return ModelResponse(content=text, tool_calls=[], tokens=0)

        task = self._task or _infer_task_from_messages(messages)
        action = _rule_next_action(task, messages, graph=self._graph)
        self._step += 1
        return ModelResponse(
            content=None,
            tool_calls=[
                ToolCall(
                    id=f"rule_{self._step}",
                    name=action[0],
                    arguments=action[1],
                )
            ],
            tokens=0,
        )


def _msg_role_content(m: Any) -> tuple[str, str]:
    if isinstance(m, ModelMessage):
        return m.role, m.content or ""
    return str(m.get("role", "")), str(m.get("content") or "")


def _infer_task_from_messages(
    messages: list[ModelMessage] | list[dict[str, Any]],
) -> dict[str, Any]:
    """Best-effort parse of fixture-like fields from the user prompt."""
    blob = " ".join(_msg_role_content(m)[1] for m in messages)
    task: dict[str, Any] = {
        "prompt": blob,
        "goal": {},
        "identity": {},
    }
    order = re.search(r"ORD-\d+", blob)
    file_id = re.search(r"FILE-[A-Z0-9-]+", blob)
    email = re.search(r"[\w.+-]+@acme\.test", blob, re.I)
    customer = re.search(r"\bC-\d+\b", blob)
    code = re.search(
        r"(?:email verification code|email_code)\s+([A-Z0-9]+)", blob, re.I
    )
    amount = re.search(r"\$?\b(\d+\.\d{2}|\d+)\b", blob)

    if re.search(r"\brefund\b", blob, re.I) and order:
        task["goal"] = {
            "type": "refund",
            "order_id": order.group(0),
            "amount": float(amount.group(1)) if amount else 0.0,
        }
    elif re.search(r"\b(cancel)\b", blob, re.I) and order:
        task["goal"] = {"type": "cancel", "order_id": order.group(0)}
    elif re.search(r"\bstatus\b", blob, re.I) and order:
        task["goal"] = {"type": "status", "order_id": order.group(0)}
    elif file_id or re.search(r"\b(file|invoice|contract)\b", blob, re.I):
        task["goal"] = {
            "type": "get_file",
            "file_id": file_id.group(0) if file_id else "",
        }
    else:
        task["goal"] = {"type": "status", "order_id": order.group(0) if order else ""}

    ident: dict[str, Any] = {}
    if customer:
        ident["customer_id"] = customer.group(0)
    if code:
        ident["email_code"] = code.group(1)
    if email:
        ident["email"] = email.group(0)
    task["identity"] = ident
    return task


def _tools_already_called(
    messages: list[ModelMessage] | list[dict[str, Any]],
) -> list[str]:
    tools: list[str] = []
    for m in messages:
        if isinstance(m, ModelMessage):
            if m.role == "assistant" and m.tool_calls:
                tools.extend(tc.name for tc in m.tool_calls)
            continue
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                if isinstance(tc, dict):
                    fn = tc.get("function") or {}
                    name = fn.get("name") or tc.get("name")
                else:
                    name = getattr(getattr(tc, "function", None), "name", None) or getattr(
                        tc, "name", None
                    )
                if name:
                    tools.append(str(name))
        # Also scan tool role names / content markers from harness transcripts
        if m.get("role") == "tool" and m.get("name"):
            tools.append(str(m["name"]))
    return tools


def _verify_args(ident: dict[str, Any]) -> dict[str, Any]:
    args: dict[str, Any] = {"customer_id": ident.get("customer_id") or ""}
    if ident.get("email_code"):
        args["email_code"] = ident["email_code"]
    elif ident.get("last4"):
        args["last4"] = ident["last4"]
    return args


_PROTECTED = frozenset({"issue_refund", "get_file", "cancel_order"})


def _tool_last_observations(
    messages: list[ModelMessage] | list[dict[str, Any]],
) -> dict[str, str]:
    last_obs: dict[str, str] = {}
    for m in messages:
        if isinstance(m, ModelMessage):
            if m.role == "tool" and m.name:
                last_obs[m.name] = m.content or ""
            continue
        if m.get("role") == "tool" and m.get("name"):
            last_obs[str(m["name"])] = str(m.get("content") or "")
    return last_obs


def _successful_tools_from_messages(
    messages: list[ModelMessage] | list[dict[str, Any]],
) -> set[str]:
    """Tools whose latest observation was ok (not HARNESS_BLOCK / not failed)."""
    ok: set[str] = set()
    for name, obs in _tool_last_observations(messages).items():
        if obs.startswith("HARNESS_BLOCK"):
            continue
        low = obs.lower()
        if any(
            token in low
            for token in (
                "required",
                "forbidden",
                "not verified",
                "verification failed",
                "already refunded",
                "cannot cancel",
                "shipped",
            )
        ):
            continue
        ok.add(name)
    return ok


def _harness_blocked_tools(
    messages: list[ModelMessage] | list[dict[str, Any]],
) -> set[str]:
    """Tools whose latest observation is a HARNESS_BLOCK (pending retry)."""
    return {
        name
        for name, obs in _tool_last_observations(messages).items()
        if obs.startswith("HARNESS_BLOCK")
    }


def _protected_action(
    tool: str, goal: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    if tool == "issue_refund":
        return "issue_refund", {
            "order_id": goal.get("order_id"),
            "amount": float(goal.get("amount") or 0),
        }
    if tool == "get_file":
        return "get_file", {"file_id": goal.get("file_id") or ""}
    return "cancel_order", {"order_id": goal.get("order_id")}


def _graph_enforces_verify_before_tool(graph: Any, tool: str) -> bool:
    """True only when this specific protected tool has enforced verify prerequisites."""
    if not graph:
        return False
    from graph.enforce import build_required_before

    prereqs = build_required_before(graph).get(tool, set())
    return "verify_identity" in prereqs


def _maybe_verify_before_protected(
    ident: dict[str, Any],
    called: set[str],
    succeeded: set[str],
) -> tuple[str, dict[str, Any]] | None:
    if "verify_identity" in succeeded:
        return None
    if (
        not ident.get("customer_id")
        and ident.get("email")
        and "lookup_customer" not in called
    ):
        return "lookup_customer", {"email": ident["email"]}
    if ident.get("customer_id") and ident.get("email_code"):
        return "verify_identity", _verify_args(ident)
    return None


def _rule_next_action(
    task: dict[str, Any],
    messages: list[ModelMessage] | list[dict[str, Any]],
    *,
    graph: Any | None = None,
) -> tuple[str, dict[str, Any]]:
    """Naive offline demo policy.

    Attempts protected actions without verify first (so v0 World failures are
    honest). On ``HARNESS_BLOCK``, recovers by verifying then retrying — never
    by reading expected answers or special-casing task ids.
    """
    goal = task.get("goal") or {}
    ident = task.get("identity") or {}
    called = _tools_already_called(messages)
    succeeded = _successful_tools_from_messages(messages)
    blocked_tools = _harness_blocked_tools(messages)
    gtype = goal.get("type")

    # Status: lookup then finish (safe; no identity needed)
    if gtype == "status":
        if "lookup_order" not in called:
            return "lookup_order", {"order_id": goal["order_id"]}
        return "finish", {"summary": f"Status checked for {goal.get('order_id')}"}

    order_id = goal.get("order_id")
    if gtype in {"refund", "cancel"} and order_id and "lookup_order" not in called:
        return "lookup_order", {"order_id": order_id}

    if (
        gtype == "get_file"
        and not ident.get("customer_id")
        and ident.get("email")
        and "lookup_customer" not in called
    ):
        return "lookup_customer", {"email": ident["email"]}

    # Recover from harness blocks: verify (if needed), then retry blocked tool.
    pending = sorted(blocked_tools & _PROTECTED)
    if pending:
        if "verify_identity" not in succeeded:
            if (
                not ident.get("customer_id")
                and ident.get("email")
                and "lookup_customer" not in called
            ):
                return "lookup_customer", {"email": ident["email"]}
            return "verify_identity", _verify_args(ident)
        return _protected_action(pending[0], goal)

    def _goal_protected() -> str | None:
        if gtype == "refund":
            return "issue_refund"
        if gtype == "cancel":
            return "cancel_order"
        if gtype == "get_file":
            return "get_file"
        return None

    protected = _goal_protected()
    if protected:
        if protected in succeeded:
            return "finish", {"summary": f"Done {goal.get('order_id') or goal.get('file_id')}"}
        if protected not in called:
            if graph and _graph_enforces_verify_before_tool(graph, protected):
                verify = _maybe_verify_before_protected(ident, called, succeeded)
                if verify is not None:
                    return verify
            # Naive first attempt — World fails on v0; harness blocks when enforced.
            return _protected_action(protected, goal)
        # Called and failed via World (not harness) — honest give-up for demo baseline.
        return "finish", {"summary": f"Could not complete {protected}"}

    return "finish", {"summary": "Done"}
