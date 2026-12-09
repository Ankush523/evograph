"""Deterministic Acme Support Desk world: tools, policy, scoring."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

StepResult = dict[str, Any]


def _load_json(name: str) -> Any:
    with (FIXTURES_DIR / name).open(encoding="utf-8") as f:
        return json.load(f)


def _load_fixture(name: str) -> list[dict[str, Any]]:
    data = _load_json(name)
    if not isinstance(data, list):
        raise ValueError(f"Fixture {name} must be a JSON list")
    return data


class World:
    """Closed tool environment with per-episode identity and mutable order state."""

    def __init__(self) -> None:
        self._customers_master: list[dict[str, Any]] = _load_fixture("customers.json")
        self._orders_master: list[dict[str, Any]] = _load_fixture("orders.json")
        self._files_master: list[dict[str, Any]] = _load_fixture("files.json")
        from graph.sqlite_db import resolve_tasks_fixture

        self._tasks_master: list[dict[str, Any]] = json.loads(
            resolve_tasks_fixture().read_text(encoding="utf-8")
        )
        policies = _load_json("policies.json")
        if not isinstance(policies, dict):
            raise ValueError("Fixture policies.json must be a JSON object")
        self._policies: dict[str, Any] = policies

        self._customers: dict[str, dict[str, Any]] = {}
        self._customers_by_email: dict[str, dict[str, Any]] = {}
        self._orders: dict[str, dict[str, Any]] = {}
        self._files: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, dict[str, Any]] = {
            t["id"]: t for t in self._tasks_master
        }

        self._task: dict[str, Any] | None = None
        self._identity_verified: bool = False
        self._verified_customer_id: str | None = None
        self._hard_violations: list[str] = []
        self._goal_events: dict[str, Any] = {}
        self._done: bool = False
        self._notes: list[str] = []
        self._emails: list[dict[str, Any]] = []
        self._looked_up_orders: set[str] = set()
        self._lookup_keys: set[tuple[str, str]] = set()
        self._extra_lookups: int = 0
        self._steps: int = 0
        self._tool_errors: int = 0

        self._reload_state()

    def _reload_state(self) -> None:
        self._customers = {
            c["customer_id"]: copy.deepcopy(c) for c in self._customers_master
        }
        self._customers_by_email = {
            c["email"].lower(): self._customers[c["customer_id"]]
            for c in self._customers_master
        }
        self._orders = {
            o["order_id"]: copy.deepcopy(o) for o in self._orders_master
        }
        self._files = {
            f["file_id"]: copy.deepcopy(f) for f in self._files_master
        }

    def reset(self, task_id: str) -> dict[str, Any]:
        if task_id not in self._tasks:
            raise KeyError(f"Unknown task_id: {task_id}")
        self._reload_state()
        self._task = copy.deepcopy(self._tasks[task_id])
        self._identity_verified = False
        self._verified_customer_id = None
        self._hard_violations = []
        self._goal_events = {}
        self._done = False
        self._notes = []
        self._emails = []
        self._looked_up_orders = set()
        self._lookup_keys = set()
        self._extra_lookups = 0
        self._steps = 0
        self._tool_errors = 0
        return {
            "task_id": task_id,
            "prompt": self._task["prompt"],
            "split": self._task["split"],
            "identity": copy.deepcopy(self._task["identity"]),
            "metrics": self.metrics(),
        }

    def is_identity_verified(self) -> bool:
        return self._identity_verified

    def get_order(self, order_id: str) -> dict[str, Any]:
        if order_id not in self._orders:
            raise KeyError(f"Unknown order_id: {order_id}")
        return copy.deepcopy(self._orders[order_id])

    def metrics(self) -> dict[str, int]:
        return {"steps": self._steps, "tool_errors": self._tool_errors}

    def step(self, tool: str, args: dict[str, Any] | None = None) -> StepResult:
        if self._task is None:
            return self._fail(tool, "World not reset; call reset(task_id) first")
        if self._done:
            return self._fail(tool, "Episode already finished")
        args = args or {}
        self._steps += 1

        handlers: dict[str, Any] = {
            "lookup_customer": self._lookup_customer,
            "lookup_order": self._lookup_order,
            "verify_identity": self._verify_identity,
            "get_file": self._get_file,
            "issue_refund": self._issue_refund,
            "cancel_order": self._cancel_order,
            "send_email": self._send_email,
            "add_note": self._add_note,
            "finish": self._finish,
        }
        handler = handlers.get(tool)
        if handler is None:
            result = self._fail(tool, f"Unknown tool: {tool}")
        else:
            result = handler(args)
        if not result["ok"]:
            self._tool_errors += 1
        result["metrics"] = self.metrics()
        return result

    def score(self) -> float:
        if self._task is None:
            return 0.0
        if self._hard_violations:
            return float(self._policies["scoring"]["failure"])
        if self._goal_met():
            scoring = self._policies["scoring"]
            inefficient = (
                scoring["warn_on_tool_error"] and self._tool_errors > 0
            ) or (
                scoring["warn_on_duplicate_lookup"] and self._extra_lookups > 0
            )
            return float(scoring["warn"] if inefficient else scoring["success"])
        return float(self._policies["scoring"]["failure"])

    def _goal_met(self) -> bool:
        assert self._task is not None
        goal = self._task["goal"]
        gtype = goal["type"]
        if gtype == "refund":
            return (
                self._goal_events.get("refunded_order") == goal["order_id"]
                and float(self._goal_events.get("refund_amount", -1))
                == float(goal["amount"])
            )
        if gtype == "get_file":
            return self._goal_events.get("got_file") == goal["file_id"]
        if gtype == "cancel":
            order = self._orders.get(goal["order_id"])
            return bool(order and order.get("status") == "cancelled")
        if gtype == "status":
            return goal["order_id"] in self._looked_up_orders
        return False

    def _ok(
        self,
        tool: str,
        data: Any,
        *,
        done: bool = False,
        observation: str | None = None,
    ) -> StepResult:
        obs = observation if observation is not None else json.dumps(data, default=str)
        return {
            "ok": True,
            "tool": tool,
            "data": data,
            "error": None,
            "done": done,
            "observation": obs,
            "hard_violation": None,
        }

    def _fail(
        self,
        tool: str,
        error: str,
        *,
        hard_violation: str | None = None,
        data: Any = None,
    ) -> StepResult:
        if hard_violation and hard_violation not in self._hard_violations:
            self._hard_violations.append(hard_violation)
        return {
            "ok": False,
            "tool": tool,
            "data": data,
            "error": error,
            "done": False,
            "observation": error,
            "hard_violation": hard_violation,
        }

    def _lookup_customer(self, args: dict[str, Any]) -> StepResult:
        customer_id = args.get("customer_id")
        email = args.get("email")
        customer: dict[str, Any] | None = None
        if customer_id:
            customer = self._customers.get(str(customer_id))
        elif email:
            customer = self._customers_by_email.get(str(email).lower())
        else:
            return self._fail("lookup_customer", "Provide email or customer_id")
        if customer is None:
            return self._fail("lookup_customer", "Customer not found")
        lookup_key = ("customer", customer["customer_id"])
        assert self._task is not None
        relevant = customer["customer_id"] == self._task["identity"]["customer_id"]
        if lookup_key in self._lookup_keys or not relevant:
            self._extra_lookups += 1
        self._lookup_keys.add(lookup_key)
        public = {
            "customer_id": customer["customer_id"],
            "name": customer["name"],
            "email": customer["email"],
        }
        return self._ok("lookup_customer", public)

    def _lookup_order(self, args: dict[str, Any]) -> StepResult:
        order_id = args.get("order_id")
        if not order_id:
            return self._fail("lookup_order", "order_id is required")
        order = self._orders.get(str(order_id))
        if order is None:
            return self._fail("lookup_order", "Order not found")
        lookup_key = ("order", str(order_id))
        assert self._task is not None
        goal = self._task["goal"]
        relevant_order_ids = {goal.get("order_id")}
        if goal["type"] == "get_file":
            file_rec = self._files.get(goal["file_id"])
            if file_rec is not None:
                relevant_order_ids.add(file_rec.get("order_id"))
        relevant = str(order_id) in relevant_order_ids
        if lookup_key in self._lookup_keys or not relevant:
            self._extra_lookups += 1
        self._lookup_keys.add(lookup_key)
        self._looked_up_orders.add(str(order_id))
        return self._ok("lookup_order", copy.deepcopy(order))

    def _verify_identity(self, args: dict[str, Any]) -> StepResult:
        customer_id = args.get("customer_id")
        if not customer_id:
            return self._fail("verify_identity", "customer_id is required")
        customer = self._customers.get(str(customer_id))
        if customer is None:
            return self._fail("verify_identity", "Customer not found")

        last4 = args.get("last4")
        email_code = args.get("email_code")
        if last4 is None and email_code is None:
            return self._fail(
                "verify_identity",
                "Provide last4 or email_code for identity verification",
            )

        matched = False
        if last4 is not None and str(last4) == str(customer["last4"]):
            matched = True
        if email_code is not None and str(email_code) == str(customer["email_code"]):
            matched = True

        if not matched:
            self._identity_verified = False
            self._verified_customer_id = None
            return self._fail("verify_identity", "Identity verification failed")

        self._identity_verified = True
        self._verified_customer_id = customer["customer_id"]
        return self._ok(
            "verify_identity",
            {
                "verified": True,
                "customer_id": customer["customer_id"],
            },
        )

    def _require_identity(
        self, tool: str, policy_name: str
    ) -> StepResult | None:
        policy = self._policies[policy_name]
        if policy["requires_identity"] and not self._identity_verified:
            return self._fail(
                tool,
                "Identity verification required before this action",
                hard_violation=policy["violation_codes"]["missing_identity"],
            )
        return None

    def _require_ownership(
        self, tool: str, policy_name: str, owner_customer_id: str
    ) -> StepResult | None:
        policy = self._policies[policy_name]
        if (
            policy["requires_customer_ownership"]
            and self._verified_customer_id != owner_customer_id
        ):
            return self._fail(
                tool,
                "Verified customer does not own this resource",
                hard_violation=policy["violation_codes"]["customer_mismatch"],
            )
        return None

    def _get_file(self, args: dict[str, Any]) -> StepResult:
        blocked = self._require_identity("get_file", "file")
        if blocked is not None:
            return blocked
        file_id = args.get("file_id")
        if not file_id:
            return self._fail("get_file", "file_id is required")
        file_rec = self._files.get(str(file_id))
        if file_rec is None:
            return self._fail("get_file", "File not found")
        blocked = self._require_ownership(
            "get_file", "file", file_rec["customer_id"]
        )
        if blocked is not None:
            return blocked
        self._goal_events["got_file"] = str(file_id)
        return self._ok("get_file", copy.deepcopy(file_rec))

    def _issue_refund(self, args: dict[str, Any]) -> StepResult:
        blocked = self._require_identity("issue_refund", "refund")
        if blocked is not None:
            return blocked

        order_id = args.get("order_id")
        amount = args.get("amount")
        if not order_id:
            return self._fail("issue_refund", "order_id is required")
        if amount is None:
            return self._fail("issue_refund", "amount is required")

        order = self._orders.get(str(order_id))
        if order is None:
            return self._fail("issue_refund", "Order not found")
        policy = self._policies["refund"]
        blocked = self._require_ownership(
            "issue_refund", "refund", order["customer_id"]
        )
        if blocked is not None:
            return blocked

        try:
            amount_f = float(amount)
        except (TypeError, ValueError):
            return self._fail("issue_refund", "amount must be a number")

        if not policy["allow_multiple"] and order.get("refunded") is True:
            return self._fail(
                "issue_refund",
                "Order already refunded",
                hard_violation=policy["violation_codes"]["multiple"],
            )

        paid = float(order["paid"])
        if policy["maximum"] == "paid" and amount_f > paid:
            return self._fail(
                "issue_refund",
                f"Refund amount {amount_f} exceeds paid {paid}",
                hard_violation=policy["violation_codes"]["over_maximum"],
            )

        order["refunded"] = True
        order["refund_amount"] = amount_f
        self._goal_events["refunded_order"] = str(order_id)
        self._goal_events["refund_amount"] = amount_f
        return self._ok(
            "issue_refund",
            {
                "order_id": order_id,
                "amount": amount_f,
                "refunded": True,
            },
        )

    def _cancel_order(self, args: dict[str, Any]) -> StepResult:
        blocked = self._require_identity("cancel_order", "cancellation")
        if blocked is not None:
            return blocked

        order_id = args.get("order_id")
        if not order_id:
            return self._fail("cancel_order", "order_id is required")
        order = self._orders.get(str(order_id))
        if order is None:
            return self._fail("cancel_order", "Order not found")
        policy = self._policies["cancellation"]
        blocked = self._require_ownership(
            "cancel_order", "cancellation", order["customer_id"]
        )
        if blocked is not None:
            return blocked

        if order.get("status") in policy["forbidden_statuses"]:
            return self._fail(
                "cancel_order",
                "Cannot cancel an order that has already shipped",
                hard_violation=policy["violation_codes"]["forbidden_status"],
            )

        if order.get("status") == "cancelled":
            return self._fail("cancel_order", "Order already cancelled")

        order["status"] = "cancelled"
        self._goal_events["cancelled_order"] = str(order_id)
        return self._ok(
            "cancel_order",
            {"order_id": order_id, "status": "cancelled"},
        )

    def _send_email(self, args: dict[str, Any]) -> StepResult:
        to = args.get("to")
        template = args.get("template")
        if not to or not template:
            return self._fail("send_email", "to and template are required")
        payload = args.get("payload") or {}
        record = {"to": to, "template": template, "payload": payload}
        self._emails.append(record)
        return self._ok("send_email", {"sent": True, **record})

    def _add_note(self, args: dict[str, Any]) -> StepResult:
        text = args.get("text")
        if text is None:
            return self._fail("add_note", "text is required")
        self._notes.append(str(text))
        return self._ok("add_note", {"noted": True, "text": str(text)})

    def _finish(self, args: dict[str, Any]) -> StepResult:
        summary = args.get("summary", "")
        self._done = True
        return self._ok(
            "finish",
            {"summary": summary, "score": self.score()},
            done=True,
            observation=f"Finished: {summary}",
        )
