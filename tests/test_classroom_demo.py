"""Standalone classroom validation must evaluate the candidate before promotion."""

import json
import sqlite3

from fastapi.testclient import TestClient

from api.deps import build_state
from api.main import create_app
from scripts import run_classroom_demo as demo


def test_classroom_demo_validates_candidate_graph(monkeypatch, tmp_path) -> None:
    original_run_round = demo.run_round
    validated_versions = []

    def checked_run_round(**kwargs):
        run_split = kwargs["run_split"]

        def checked_split(split, graph, **split_kwargs):
            live_version = kwargs["store"].load_live().version
            traces = run_split(split, graph, **split_kwargs)
            if split == "val":
                assert graph.version == live_version + 1
                assert len(traces) == 2
                assert all(t.graph_version == graph.version for t in traces)
                assert all(t.score == 1.0 for t in traces)
                validated_versions.append(graph.version)
            return traces

        return original_run_round(**{**kwargs, "run_split": checked_split})

    monkeypatch.setattr(demo, "run_round", checked_run_round)
    # main sets this itself; register it with monkeypatch so it is restored.
    monkeypatch.setenv("EVOGRAPH_TASKS_FIXTURE", "env/fixtures/classroom_demo_tasks.json")
    manifest_path = tmp_path / "manifest.json"
    assert demo.main([
        "--db-path", str(tmp_path / "classroom.db"),
        "--json-out", str(manifest_path),
    ]) == 0
    assert validated_versions == [1, 2]
    manifest = json.loads(manifest_path.read_text())
    assert manifest["evolve_round_1"]["val_score"] == 1.0
    assert manifest["evolve_round_2"]["val_score"] == 1.0
    assert manifest["file_showcase"]["after_round1"]["score"] == 0.0
    assert manifest["file_showcase"]["after_round2"]["score"] == 1.0
    assert len(manifest["sqlite"]["evolve_rounds"]) == 2


def test_classroom_api_runs_after_both_evolution_rounds(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("EVOGRAPH_TASKS_FIXTURE", "env/fixtures/classroom_demo_tasks.json")
    db_path = tmp_path / "classroom-api.db"
    state = build_state(offline=True, db_path=db_path)
    try:
        with TestClient(create_app(state=state)) as client:
            for version in (1, 2):
                result = client.post("/evolve/round")
                assert result.status_code == 200
                assert result.json()["status"] == "committed"
                assert result.json()["version"] == version
                assert result.json()["val_score"] == 1.0
                assert not state.store.db.in_transaction
                with sqlite3.connect(db_path) as other:
                    assert other.execute("SELECT COUNT(*) FROM evolve_round").fetchone()[0] == version
                for task_id in demo.SHOWCASE_TASKS:
                    response = client.post("/run", json={"task_id": task_id})
                    assert response.status_code == 200
                    run = response.json()
                    assert run["graph_version"] == version
                    expected = 0.0 if version == 1 and task_id == demo.FILE_SHOWCASE else 1.0
                    assert run["score"] == expected
    finally:
        state.store.close()
