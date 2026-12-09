"""SQLite connection helpers and schema bootstrap."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

_tx_depth = threading.local()

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "database" / "schema.sql"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS = REPO_ROOT / "env" / "fixtures" / "tasks.json"
CLASSROOM_DB = REPO_ROOT / "data" / "classroom_demo.db"
CLASSROOM_TASKS = REPO_ROOT / "env" / "fixtures" / "classroom_demo_tasks.json"
DEFAULT_DB = REPO_ROOT / "data" / "evograph.db"


def _normalize_db_path(raw: Path | str) -> Path:
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()


def _using_classroom_tasks() -> bool:
    fixture = resolve_tasks_fixture()
    return (
        fixture.name == CLASSROOM_TASKS.name
        or "classroom_demo_tasks" in fixture.name
    )


def resolve_evograph_db_path(db_path: Path | str | None = None) -> Path:
    """Pick SQLite file; classroom task fixture must not write to ``evograph.db`` by mistake."""
    classroom_tasks = _using_classroom_tasks()
    raw = db_path if db_path is not None else os.environ.get("EVOGRAPH_DB")
    if raw:
        p = _normalize_db_path(raw)
        if classroom_tasks and p.name == "evograph.db":
            return CLASSROOM_DB.resolve()
        return p
    if classroom_tasks:
        return CLASSROOM_DB.resolve()
    return DEFAULT_DB.resolve()


def resolve_tasks_fixture() -> Path:
    """Tasks JSON path (``EVOGRAPH_TASKS_FIXTURE`` overrides default)."""
    override = os.environ.get("EVOGRAPH_TASKS_FIXTURE")
    if not override:
        return DEFAULT_TASKS
    path = Path(override)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(path: Path | str) -> sqlite3.Connection:
    db = sqlite3.connect(str(path), timeout=30, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA journal_mode = WAL")
    return db


def _transaction_depth() -> int:
    return int(getattr(_tx_depth, "value", 0) or 0)


@contextmanager
def transaction(db: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """BEGIN IMMEDIATE; nested calls join the outer transaction."""
    outer = _transaction_depth()
    if outer > 0:
        _tx_depth.value = outer + 1
        try:
            yield db
        finally:
            _tx_depth.value = outer
        return
    try:
        db.execute("BEGIN IMMEDIATE")
        _tx_depth.value = 1
        yield db
        db.commit()
    except Exception:
        if db.in_transaction:
            db.rollback()
        raise
    finally:
        _tx_depth.value = 0


def commit_if_idle(db: sqlite3.Connection) -> None:
    """Commit implicit writes (e.g. guidance cache) outside ``transaction()`` blocks."""
    if _transaction_depth() == 0 and db.in_transaction:
        db.commit()


def apply_schema(db: sqlite3.Connection) -> None:
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    db.executescript(sql)


def schema_initialized(db: sqlite3.Connection) -> bool:
    row = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='graph_version'"
    ).fetchone()
    return row is not None


def initialize_db(db: sqlite3.Connection) -> None:
    if not schema_initialized(db):
        apply_schema(db)
    sync_acme_tasks(db)


def sync_acme_tasks(db: sqlite3.Connection, *, fixture: Path | None = None) -> None:
    path = fixture or resolve_tasks_fixture()
    if not path.is_file():
        return
    tasks = json.loads(path.read_text(encoding="utf-8"))
    now = utcnow_iso()
    for t in tasks:
        goal = t.get("goal")
        db.execute(
            """
            INSERT INTO acme_task (task_key, split, prompt, task_type, goal_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_key) DO UPDATE SET
                split=excluded.split,
                prompt=excluded.prompt,
                goal_json=excluded.goal_json
            """,
            (
                t["id"],
                t["split"],
                t["prompt"],
                str((goal or {}).get("type", "support")),
                json.dumps(goal) if goal else None,
                now,
            ),
        )
    db.commit()


def json_loads(raw: str | None) -> Any:
    if not raw:
        return None
    return json.loads(raw)