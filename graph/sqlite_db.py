"""SQLite connection helpers and schema bootstrap."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "database" / "schema.sql"
FIXTURES = Path(__file__).resolve().parents[1] / "env" / "fixtures" / "tasks.json"


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(path: Path | str) -> sqlite3.Connection:
    db = sqlite3.connect(str(path), timeout=30, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA journal_mode = WAL")
    return db


@contextmanager
def transaction(db: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    try:
        db.execute("BEGIN IMMEDIATE")
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise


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


def sync_acme_tasks(db: sqlite3.Connection) -> None:
    if not FIXTURES.is_file():
        return
    tasks = json.loads(FIXTURES.read_text(encoding="utf-8"))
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