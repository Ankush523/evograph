"""Shared SQLite fixtures for EvoGraph tests."""

from __future__ import annotations

import pytest

from graph.store import GraphStore


@pytest.fixture
def db_path(tmp_path) -> str:
    return str(tmp_path / "evograph.test.db")


@pytest.fixture
def store(db_path: str) -> GraphStore:
    return GraphStore(db_path=db_path)