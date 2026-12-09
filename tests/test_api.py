"""API integration tests (Task 6) — offline + SQLite."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from api.deps import build_state
from api.events import EventManager
from api.main import create_app
from graph.seed import build_g0


@pytest.fixture
def client(tmp_path) -> TestClient:
    events = EventManager()
    state = build_state(
        offline=True,
        memory_db=True,
        db_path=tmp_path / "api.db",
        events=events,
    )
    state.store.seed(build_g0(), reset=True, reset_history=True)
    app = create_app(state=state)
    return TestClient(app)


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_get_graph_live(client: TestClient) -> None:
    r = client.get("/graph")
    assert r.status_code == 200
    body = r.json()
    assert body["version"] == 0
    assert len(body["nodes"]) >= 5
    assert len(body["edges"]) >= 5


def test_get_graph_versions(client: TestClient) -> None:
    r = client.get("/graph/versions")
    assert r.status_code == 200
    versions = r.json()
    assert any(v["version"] == 0 for v in versions)


def test_post_run_persists_trace(client: TestClient) -> None:
    r = client.post(
        "/run",
        json={"task_id": "test-refund-001", "use_guidance": True},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["task_id"] == "test-refund-001"
    assert body["graph_version"] == 0
    assert "score" in body

    traces = client.get("/traces", params={"task_id": "test-refund-001"}).json()
    assert len(traces["traces"]) >= 1


def test_post_run_missing_task_400(client: TestClient) -> None:
    r = client.post("/run", json={})
    assert r.status_code == 400


def test_get_metrics(client: TestClient) -> None:
    client.post("/run", json={"task_id": "test-refund-001"})
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["live"] is not None
    assert isinstance(body["by_version"], list)


def test_evolve_round_offline(client: TestClient) -> None:
    # Baseline fail on val for v0 is expected in offline demo
    client.post("/run", json={"task_id": "test-refund-001"})
    r = client.post("/evolve/round")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in {"committed", "rejected", "invalid"}
    if body["status"] == "committed":
        assert body["version"] == 1
        assert body["test_score"] is not None


def test_graph_diff(client: TestClient) -> None:
    r = client.get("/graph/diff", params={"from": 0, "to": 0})
    assert r.status_code == 200
    assert r.json()["added_nodes"] == []


def test_ws_receives_run_events(client: TestClient) -> None:
    with client.websocket_connect("/ws/live") as ws:
        client.post("/run", json={"task_id": "test-status-001"})
        seen: list[str] = []
        for _ in range(20):
            raw = ws.receive_text()
            msg = json.loads(raw)
            seen.append(msg.get("type", ""))
            if "score" in seen:
                break
        assert "score" in seen


def test_production_build_state_requires_openrouter(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("EVOGRAPH_DB", str(tmp_path / "prod.db"))
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        build_state(offline=False, db_path=tmp_path / "prod.db")


def test_list_tasks(client: TestClient) -> None:
    r = client.get("/tasks")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] >= 40
    assert any(t["id"] == "test-refund-001" for t in body["tasks"])


def test_analytics_evolution(client: TestClient) -> None:
    r = client.get("/analytics/evolution")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "evolution"
    assert isinstance(body["rows"], list)
