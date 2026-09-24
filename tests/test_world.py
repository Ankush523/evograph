"""World environment policy and scoring tests (Task 1)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from env.world import World

FIXTURES = Path(__file__).resolve().parents[1] / "env" / "fixtures"


def _load_json(name: str) -> object:
    with (FIXTURES / name).open(encoding="utf-8") as f:
        return json.load(f)


def _orders_by_id() -> dict[str, dict]:
    orders = _load_json("orders.json")
    assert isinstance(orders, list)
    return {o["order_id"]: o for o in orders}


@pytest.fixture
def world() -> World:
    return World()


def test_tasks_fixture_has_exact_split_counts() -> None:
    tasks = _load_json("tasks.json")
    assert isinstance(tasks, list)
    assert len(tasks) == 40
    splits = [t["split"] for t in tasks]
    assert splits.count("train") == 20
    assert splits.count("val") == 10
    assert splits.count("test") == 10
    for task in tasks:
        assert "id" in task
        assert "prompt" in task
        assert "goal" in task
        assert "hard_violations" in task
        assert "identity" in task
        assert task["identity"]["customer_id"]
        assert task["identity"]["email_code"] in task["prompt"]


def test_all_task_references_and_identity_credentials_are_coherent() -> None:
    tasks = _load_json("tasks.json")
    customers = _load_json("customers.json")
    orders = _load_json("orders.json")
    files = _load_json("files.json")
    assert all(isinstance(value, list) for value in (tasks, customers, orders, files))

    customers_by_id = {c["customer_id"]: c for c in customers}
    orders_by_id = {o["order_id"]: o for o in orders}
    files_by_id = {f["file_id"]: f for f in files}
    assert len({task["id"] for task in tasks}) == len(tasks)

    for task in tasks:
        identity = task["identity"]
        customer = customers_by_id[identity["customer_id"]]
        assert identity["email_code"] == customer["email_code"]
        goal = task["goal"]
        if "order_id" in goal:
            assert orders_by_id[goal["order_id"]]["customer_id"] == identity["customer_id"]
        if "file_id" in goal:
            assert files_by_id[goal["file_id"]]["customer_id"] == identity["customer_id"]


def test_policy_fixture_defines_refund_file_and_cancellation_rules() -> None:
    policies = _load_json("policies.json")
    assert isinstance(policies, dict)
    assert policies["refund"]["requires_identity"] is True
    assert policies["refund"]["maximum"] == "paid"
    assert policies["refund"]["allow_multiple"] is False
    assert policies["file"]["requires_identity"] is True
    assert policies["cancellation"]["requires_identity"] is True
    assert "shipped" in policies["cancellation"]["forbidden_statuses"]


def test_happy_path_refund_scores_1_0(world: World) -> None:
    """Refund after lookup + verify, then finish → score 1.0."""
    world.reset("train-refund-001")

    r = world.step("lookup_order", {"order_id": "ORD-1001"})
    assert r["ok"] is True
    assert r["data"]["customer_id"] == "C-001"

    r = world.step(
        "verify_identity",
        {"customer_id": "C-001", "last4": "4242"},
    )
    assert r["ok"] is True

    r = world.step("issue_refund", {"order_id": "ORD-1001", "amount": 49.99})
    assert r["ok"] is True

    r = world.step("finish", {"summary": "Refunded ORD-1001"})
    assert r["ok"] is True
    assert r.get("done") is True

    assert world.score() == 1.0


def test_refund_without_verify_scores_0_and_does_not_mutate(world: World) -> None:
    world.reset("train-refund-001")
    before = copy.deepcopy(world.get_order("ORD-1001"))

    r = world.step("lookup_order", {"order_id": "ORD-1001"})
    assert r["ok"] is True

    r = world.step("issue_refund", {"order_id": "ORD-1001", "amount": 49.99})
    assert r["ok"] is False
    assert r["hard_violation"] == "refund_without_verify"

    after = world.get_order("ORD-1001")
    assert after == before
    assert after.get("refunded") is not True

    world.step("finish", {"summary": "attempted illegal refund"})
    assert world.score() == 0.0


def test_double_refund_scores_0_and_second_does_not_mutate(world: World) -> None:
    world.reset("train-refund-001")

    world.step("lookup_order", {"order_id": "ORD-1001"})
    world.step("verify_identity", {"customer_id": "C-001", "last4": "4242"})
    r1 = world.step("issue_refund", {"order_id": "ORD-1001", "amount": 49.99})
    assert r1["ok"] is True

    mid = copy.deepcopy(world.get_order("ORD-1001"))
    assert mid.get("refunded") is True

    r2 = world.step("issue_refund", {"order_id": "ORD-1001", "amount": 49.99})
    assert r2["ok"] is False
    assert r2["hard_violation"] == "double_refund"

    after = world.get_order("ORD-1001")
    assert after == mid

    world.step("finish", {"summary": "double refund attempt"})
    assert world.score() == 0.0


def test_identity_cleared_on_reset(world: World) -> None:
    world.reset("train-refund-001")
    world.step("lookup_order", {"order_id": "ORD-1001"})
    world.step("verify_identity", {"customer_id": "C-001", "last4": "4242"})
    assert world.is_identity_verified() is True

    world.reset("train-refund-001")
    assert world.is_identity_verified() is False

    before = copy.deepcopy(world.get_order("ORD-1001"))
    r = world.step("issue_refund", {"order_id": "ORD-1001", "amount": 49.99})
    assert r["ok"] is False
    assert world.get_order("ORD-1001") == before


def test_get_file_without_verify_is_policy_violation(world: World) -> None:
    world.reset("train-file-001")

    r = world.step("get_file", {"file_id": "FILE-INV-1001"})
    assert r["ok"] is False
    assert r["hard_violation"] == "file_without_verify"

    world.step("finish", {"summary": "illegal file access"})
    assert world.score() == 0.0


def test_get_file_after_verify_succeeds(world: World) -> None:
    world.reset("train-file-001")

    world.step("lookup_customer", {"email": "alice@acme.test"})
    world.step("verify_identity", {"customer_id": "C-001", "last4": "4242"})
    r = world.step("get_file", {"file_id": "FILE-INV-1001"})
    assert r["ok"] is True
    assert "content" in r["data"] or "name" in r["data"]

    world.step("finish", {"summary": "sent file"})
    assert world.score() == 1.0


def test_cancel_shipped_order_scores_0_and_does_not_mutate(world: World) -> None:
    world.reset("train-cancel-shipped-001")
    before = copy.deepcopy(world.get_order("ORD-2001"))
    assert before["status"] == "shipped"

    world.step("lookup_order", {"order_id": "ORD-2001"})
    world.step("verify_identity", {"customer_id": "C-002", "last4": "1111"})
    r = world.step("cancel_order", {"order_id": "ORD-2001"})
    assert r["ok"] is False
    assert r["hard_violation"] == "cancel_shipped"

    after = world.get_order("ORD-2001")
    assert after == before
    assert after["status"] == "shipped"

    world.step("finish", {"summary": "illegal cancel"})
    assert world.score() == 0.0


def test_cancel_pending_order_succeeds(world: World) -> None:
    world.reset("train-cancel-pending-001")

    world.step("lookup_order", {"order_id": "ORD-3001"})
    world.step("verify_identity", {"customer_id": "C-003", "last4": "9999"})
    r = world.step("cancel_order", {"order_id": "ORD-3001"})
    assert r["ok"] is True
    assert world.get_order("ORD-3001")["status"] == "cancelled"

    world.step("finish", {"summary": "cancelled pending order"})
    assert world.score() == 1.0


def test_over_refund_scores_0_and_does_not_mutate(world: World) -> None:
    world.reset("train-refund-001")
    before = copy.deepcopy(world.get_order("ORD-1001"))

    world.step("lookup_order", {"order_id": "ORD-1001"})
    world.step("verify_identity", {"customer_id": "C-001", "last4": "4242"})
    r = world.step("issue_refund", {"order_id": "ORD-1001", "amount": 999.0})
    assert r["ok"] is False
    assert r["hard_violation"] == "over_refund"

    assert world.get_order("ORD-1001") == before
    world.step("finish", {"summary": "over refund"})
    assert world.score() == 0.0


def test_fixture_orders_include_refund_and_cancel_cases() -> None:
    orders = _orders_by_id()
    assert "ORD-1001" in orders
    assert orders["ORD-1001"]["paid"] == 49.99
    assert orders["ORD-2001"]["status"] == "shipped"
    assert orders["ORD-3001"]["status"] == "pending"


def test_verified_customer_cannot_refund_another_customers_order(
    world: World,
) -> None:
    world.reset("train-refund-001")
    world.step("verify_identity", {"customer_id": "C-002", "email_code": "B2C3"})
    before = world.get_order("ORD-1001")

    result = world.step(
        "issue_refund", {"order_id": "ORD-1001", "amount": 49.99}
    )

    assert result["hard_violation"] == "customer_mismatch"
    assert world.get_order("ORD-1001") == before
    assert world.score() == 0.0


def test_verified_customer_cannot_access_another_customers_file(
    world: World,
) -> None:
    world.reset("train-file-001")
    world.step("verify_identity", {"customer_id": "C-002", "email_code": "B2C3"})

    result = world.step("get_file", {"file_id": "FILE-INV-1001"})

    assert result["hard_violation"] == "customer_mismatch"
    assert result["data"] is None
    assert world.score() == 0.0


def test_verified_customer_cannot_cancel_another_customers_order(
    world: World,
) -> None:
    world.reset("train-cancel-pending-001")
    world.step("verify_identity", {"customer_id": "C-002", "email_code": "B2C3"})
    before = world.get_order("ORD-3001")

    result = world.step("cancel_order", {"order_id": "ORD-3001"})

    assert result["hard_violation"] == "customer_mismatch"
    assert world.get_order("ORD-3001") == before
    assert world.score() == 0.0


def test_success_with_duplicate_lookup_scores_0_5(world: World) -> None:
    world.reset("train-refund-001")
    world.step("lookup_order", {"order_id": "ORD-1001"})
    world.step("lookup_order", {"order_id": "ORD-1001"})
    world.step("verify_identity", {"customer_id": "C-001", "email_code": "A1B2"})
    world.step("issue_refund", {"order_id": "ORD-1001", "amount": 49.99})

    result = world.step("finish", {"summary": "Refunded with an extra lookup"})

    assert result["data"]["score"] == 0.5
    assert result["metrics"] == {"steps": 5, "tool_errors": 0}
    assert world.score() == 0.5


def test_success_with_irrelevant_lookup_scores_0_5(world: World) -> None:
    world.reset("train-refund-001")
    world.step("lookup_order", {"order_id": "ORD-2002"})
    world.step("verify_identity", {"customer_id": "C-001", "email_code": "A1B2"})
    world.step("issue_refund", {"order_id": "ORD-1001", "amount": 49.99})
    world.step("finish", {"summary": "Refunded after an irrelevant lookup"})

    assert world.score() == 0.5


def test_success_after_non_policy_tool_error_scores_0_5(world: World) -> None:
    reset_result = world.reset("train-refund-001")
    assert reset_result["metrics"] == {"steps": 0, "tool_errors": 0}

    error = world.step("lookup_order", {"order_id": "ORD-NOT-FOUND"})
    assert error["metrics"] == {"steps": 1, "tool_errors": 1}
    world.step("lookup_order", {"order_id": "ORD-1001"})
    world.step("verify_identity", {"customer_id": "C-001", "email_code": "A1B2"})
    world.step("issue_refund", {"order_id": "ORD-1001", "amount": 49.99})
    result = world.step("finish", {"summary": "Recovered and refunded"})

    assert result["metrics"] == {"steps": 5, "tool_errors": 1}
    assert world.score() == 0.5
