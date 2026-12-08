"""Named SQL analytics (see database/analytics.sql)."""

from __future__ import annotations

import re
from pathlib import Path

_ANALYTICS_SQL = Path(__file__).resolve().parents[1] / "database" / "analytics.sql"

_NAMES = (
    "path-length",
    "procedures",
    "transitions",
    "failures",
    "task-types",
    "blocks",
    "evolution",
)


def _load_queries() -> dict[str, str]:
    text = _ANALYTICS_SQL.read_text(encoding="utf-8")
    parts = re.split(r"^--\s+([a-z0-9-]+)", text, flags=re.MULTILINE | re.IGNORECASE)
    queries: dict[str, str] = {}
    i = 1
    while i + 1 < len(parts):
        name = parts[i].strip()
        body = parts[i + 1].strip()
        if body.endswith(";"):
            body = body[:-1].strip()
        if name in _NAMES:
            queries[name] = body
        i += 2
    missing = [n for n in _NAMES if n not in queries]
    if missing:
        raise RuntimeError(f"missing analytics queries: {missing}")
    return queries


QUERIES: dict[str, str] = _load_queries()


def list_analytics() -> list[str]:
    return list(_NAMES)


def rows_to_dicts(cursor) -> list[dict]:
    cols = [d[0] for d in cursor.description]
    return [dict(zip(cols, row, strict=True)) for row in cursor.fetchall()]