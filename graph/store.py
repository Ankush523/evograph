"""SQLite-backed immutable procedural graph store (single source of truth)."""

from __future__ import annotations

import json
import math
import os
import sqlite3
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from graph.schema import (
    Edge,
    Graph,
    GraphMeta,
    Node,
    RejectedEdit,
    Trace,
    VersionSummary,
)
from graph.sqlite_db import (
    commit_if_idle,
    connect,
    resolve_evograph_db_path,
    initialize_db,
    json_loads,
    sync_acme_tasks,
    transaction,
    utcnow_iso,
)

LIVE_META_ID = "live"
DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "evograph.db"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class GraphStore:
    """Persistent procedural graph + execution history in SQLite."""

    def __init__(
        self,
        db: Any | None = None,
        *,
        db_path: Path | str | None = None,
        mongodb_uri: str | None = None,  # deprecated, ignored
    ) -> None:
        if mongodb_uri:
            raise ValueError("MongoDB is removed; set EVOGRAPH_DB or pass db_path=")
        if db is not None and isinstance(db, sqlite3.Connection):
            self._conn = db
            self._owns = False
            self._db_path: Path | None = None
        else:
            path = resolve_evograph_db_path(db_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db_path = path
            self._conn = connect(path)
            self._owns = True
        initialize_db(self._conn)

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    @property
    def db(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        if self._owns:
            self._conn.close()

    def load_live(self) -> Graph:
        row = self._conn.execute(
            "SELECT version FROM graph_live WHERE singleton_id = 1"
        ).fetchone()
        if row is None:
            raise ValueError("no live graph; seed first")
        return self.load_version(int(row["version"]))

    def load_version(self, version: int) -> Graph:
        nodes = [
            _node_from_row(r)
            for r in self._conn.execute(
                "SELECT * FROM graph_node WHERE version = ?", (version,)
            )
        ]
        edges = [
            _edge_from_row(r)
            for r in self._conn.execute(
                "SELECT * FROM graph_edge WHERE version = ?", (version,)
            )
        ]
        if not nodes:
            raise ValueError(f"no graph for version {version}")
        return Graph(version=version, nodes=nodes, edges=edges)

    def seed(
        self,
        graph: Graph,
        val_score: float = 0.0,
        *,
        reset: bool = False,
        reset_history: bool = False,
    ) -> Graph:
        if reset_history and not reset:
            raise ValueError("reset_history requires reset=True")
        sync_acme_tasks(self._conn)
        try:
            live = self._conn.execute(
                "SELECT version FROM graph_live WHERE singleton_id = 1"
            ).fetchone()
        except sqlite3.Error:
            live = None
        if live is not None and not reset:
            existing = self.load_version(int(live["version"]))
            if _same_topology(existing, graph):
                return existing
            raise ValueError("graph already seeded; pass reset=True to overwrite")
        if reset:
            self._clear_graph_tables()
        if reset_history:
            self._clear_history_tables()
        version = graph.version
        self.write_candidate_snapshot(
            graph,
            GraphMeta(
                version=version,
                val_score=val_score,
                notes="seed G0",
                reason="seed",
                parent=None,
            ),
        )
        return self.promote_live(version)

    def write_candidate_snapshot(
        self, graph: Graph, meta: GraphMeta
    ) -> VersionSummary:
        version = meta.version
        if version != graph.version:
            raise ValueError("meta.version must match graph.version")
        self._assert_version_unused(version)
        parent = meta.parent
        if parent is None:
            row = self._conn.execute(
                "SELECT version FROM graph_live WHERE singleton_id = 1"
            ).fetchone()
            if row:
                parent = int(row["version"])
        created_at = meta.committed_at or _utcnow()
        created_iso = (
            created_at.isoformat()
            if isinstance(created_at, datetime)
            else str(created_at)
        )
        status = meta.status if meta.status != "committed" else "candidate"
        try:
            with transaction(self._conn):
                self._conn.execute(
                    """
                    INSERT INTO graph_version (
                        version, parent, status, val_score, test_score, train_score,
                        edits_json, reason, notes, node_count, edge_count, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        version,
                        parent,
                        status,
                        meta.val_score,
                        meta.test_score,
                        meta.train_score,
                        json.dumps(meta.edits or []),
                        meta.reason or meta.notes,
                        meta.notes,
                        len(graph.nodes),
                        len(graph.edges),
                        created_iso,
                    ),
                )
                self._write_snapshot(graph, version)
                self._assert_snapshot_complete(graph, version)
        except Exception:
            self._rollback_version(version)
            raise
        return self._summary_from_version(version)

    def promote_live(
        self,
        version: int,
        *,
        val_score: float | None = None,
        test_score: float | None = None,
        notes: str | None = None,
    ) -> Graph:
        summary = self._conn.execute(
            "SELECT * FROM graph_version WHERE version = ?", (version,)
        ).fetchone()
        if summary is None:
            raise ValueError(f"no snapshot for version {version}; write it first")
        self._assert_snapshot_matches_summary(version, summary)
        resolved_val = (
            val_score if val_score is not None else summary["val_score"] or 0.0
        )
        resolved_test = (
            test_score if test_score is not None else summary["test_score"]
        )
        resolved_notes = notes if notes is not None else summary["notes"] or ""
        now = utcnow_iso()
        with transaction(self._conn):
            self._conn.execute(
                """
                UPDATE graph_version
                SET status = 'committed', val_score = ?, test_score = ?, notes = ?,
                    committed_at = ?
                WHERE version = ?
                """,
                (resolved_val, resolved_test, resolved_notes, now, version),
            )
            self._conn.execute(
                """
                INSERT INTO graph_live (singleton_id, version) VALUES (1, ?)
                ON CONFLICT(singleton_id) DO UPDATE SET version = excluded.version
                """,
                (version,),
            )
        return self.load_version(version)

    def update_live_scores(
        self,
        version: int,
        *,
        val_score: float | None = None,
        test_score: float | None = None,
        notes: str | None = None,
    ) -> None:
        live = self._conn.execute(
            "SELECT version FROM graph_live WHERE singleton_id = 1"
        ).fetchone()
        if live is None:
            raise ValueError("no live graph; seed first")
        live_version = int(live["version"])
        if version != live_version:
            raise ValueError(
                f"update_live_scores cannot change live version "
                f"(requested {version}, live is {live_version})"
            )
        if (
            self._conn.execute(
                "SELECT 1 FROM graph_version WHERE version = ?", (version,)
            ).fetchone()
            is None
        ):
            raise ValueError(f"no snapshot for version {version}")
        sets: list[str] = []
        params: list[Any] = []
        if val_score is not None:
            sets.append("val_score = ?")
            params.append(val_score)
        if test_score is not None:
            sets.append("test_score = ?")
            params.append(test_score)
        if notes is not None:
            sets.append("notes = ?")
            params.append(notes)
        if not sets:
            return
        params.append(version)
        with transaction(self._conn):
            self._conn.execute(
                f"UPDATE graph_version SET {', '.join(sets)} WHERE version = ?",
                params,
            )

    def commit_snapshot(self, graph: Graph, meta: GraphMeta) -> Graph:
        self.write_candidate_snapshot(graph, meta)
        return self.promote_live(
            meta.version,
            val_score=meta.val_score,
            test_score=meta.test_score,
            notes=meta.notes,
        )

    def list_versions(self) -> list[VersionSummary]:
        rows = self._conn.execute(
            "SELECT * FROM graph_version ORDER BY version"
        ).fetchall()
        return [self._summary_from_row(r) for r in rows]

    def diff_versions(
        self, from_version: int, to_version: int
    ) -> dict[str, list[Node] | list[Edge]]:
        a = self.load_version(from_version)
        b = self.load_version(to_version)
        a_nodes = {n.id: n for n in a.nodes}
        b_nodes = {n.id: n for n in b.nodes}
        a_edges = {(e.from_id, e.relation, e.to_id): e for e in a.edges}
        b_edges = {(e.from_id, e.relation, e.to_id): e for e in b.edges}
        return {
            "added_nodes": [b_nodes[i] for i in b_nodes.keys() - a_nodes.keys()],
            "removed_nodes": [a_nodes[i] for i in a_nodes.keys() - b_nodes.keys()],
            "added_edges": [b_edges[k] for k in b_edges.keys() - a_edges.keys()],
            "removed_edges": [a_edges[k] for k in a_edges.keys() - b_edges.keys()],
        }

    def persist_trace(self, trace: Trace | Mapping[str, Any]) -> int:
        validated = trace if isinstance(trace, Trace) else Trace(**dict(trace))
        now = utcnow_iso()
        success = 1 if validated.score > 0 and validated.outcome == "success" else 0
        with transaction(self._conn):
            self._conn.execute(
                """
                INSERT OR IGNORE INTO acme_task (task_key, split, prompt, task_type, created_at)
                VALUES (?, ?, ?, 'support', ?)
                """,
                (validated.task_id, validated.split, validated.task_id, now),
            )
            cur = self._conn.execute(
                """
                INSERT INTO execution (
                    task_key, graph_version, split, evolve_round, score, steps, tokens,
                    guidance_cache_hits, enforced_blocks, outcome, success,
                    messages_json, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    validated.task_id,
                    validated.graph_version,
                    validated.split,
                    validated.round,
                    validated.score,
                    validated.steps,
                    validated.tokens,
                    validated.guidance_cache_hits,
                    validated.enforced_blocks,
                    validated.outcome,
                    success,
                    json.dumps(validated.messages),
                    now,
                    now,
                ),
            )
            execution_id = int(cur.lastrowid)
            for action in validated.actions:
                tool = str(action.get("tool", ""))
                proc = str(action.get("node") or tool or "unknown")
                obs = str(action.get("observation") or "")
                blocked = 1 if "HARNESS_BLOCK" in obs else 0
                self._conn.execute(
                    """
                    INSERT INTO execution_step (
                        execution_id, step_number, procedure_key, tool_name, args_json,
                        observation, ok, harness_block, node_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        execution_id,
                        int(action.get("t") or 0),
                        proc,
                        tool,
                        json.dumps(action.get("args") or {}),
                        obs,
                        1 if action.get("ok") else 0,
                        blocked,
                        action.get("node"),
                    ),
                )
                if blocked:
                    self._conn.execute(
                        """
                        INSERT INTO enforcer_decision (
                            execution_id, step_number, from_node, attempted_tool,
                            message, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            execution_id,
                            int(action.get("t") or 0),
                            action.get("node"),
                            tool,
                            obs,
                            now,
                        ),
                    )
        return execution_id

    def list_traces(
        self,
        *,
        split: str | None = None,
        graph_version: int | None = None,
        task_id: str | None = None,
        as_models: bool = False,
    ) -> list[dict[str, Any]] | list[Trace]:
        clauses: list[str] = []
        params: list[Any] = []
        if split is not None:
            clauses.append("split = ?")
            params.append(split)
        if graph_version is not None:
            clauses.append("graph_version = ?")
            params.append(graph_version)
        if task_id is not None:
            clauses.append("task_key = ?")
            params.append(task_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM execution{where} ORDER BY execution_id", params
        ).fetchall()
        docs = [_execution_to_trace_doc(self._conn, r) for r in rows]
        if not as_models:
            return docs
        return [
            Trace(**{k: v for k, v in d.items() if k not in ("_id", "trace_id")})
            for d in docs
        ]

    def persist_rejected_edit(self, edit: RejectedEdit | Mapping[str, Any]) -> int:
        validated = edit if isinstance(edit, RejectedEdit) else RejectedEdit(**dict(edit))
        cur = self._conn.execute(
            """
            INSERT INTO rejected_edit (
                from_version, proposed_version, edits_json,
                val_score_before, val_score_after, train_context_excerpt, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                validated.from_version,
                validated.proposed_version,
                json.dumps(validated.edits),
                validated.val_score_before,
                validated.val_score_after,
                validated.train_context_excerpt,
                utcnow_iso(),
            ),
        )
        return int(cur.lastrowid)

    def list_rejected_edits(
        self, *, as_models: bool = False
    ) -> list[dict[str, Any]] | list[RejectedEdit]:
        rows = self._conn.execute(
            "SELECT * FROM rejected_edit ORDER BY rejected_id"
        ).fetchall()
        docs = [
            {
                "_id": int(r["rejected_id"]),
                "from_version": r["from_version"],
                "proposed_version": r["proposed_version"],
                "edits": json_loads(r["edits_json"]) or [],
                "val_score_before": r["val_score_before"],
                "val_score_after": r["val_score_after"],
                "train_context_excerpt": r["train_context_excerpt"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
        if not as_models:
            return docs
        return [RejectedEdit(**d) for d in docs]

    def persist_evolve_round(
        self,
        *,
        round_number: int,
        parent_version: int,
        candidate_version: int | None,
        status: str,
        val_score: float | None,
        test_score: float | None,
        train_score: float | None,
        rationale: str,
        error: str | None,
    ) -> int:
        cur = self._conn.execute(
            """
            INSERT INTO evolve_round (
                round_number, parent_version, candidate_version, status,
                val_score, test_score, train_score, rationale, error, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                round_number,
                parent_version,
                candidate_version,
                status,
                val_score,
                test_score,
                train_score,
                rationale,
                error,
                utcnow_iso(),
            ),
        )
        commit_if_idle(self._conn)
        return int(cur.lastrowid)

    def aggregate_metrics(
        self, *, split: str | None = None
    ) -> list[dict[str, Any]]:
        params: list[Any] = []
        split_clause = ""
        if split is not None:
            split_clause = "WHERE split = ?"
            params.append(split)
        rows = self._conn.execute(
            f"""
            SELECT graph_version,
                   COUNT(*) AS count,
                   AVG(score) AS mean_score,
                   AVG(steps) AS mean_steps,
                   AVG(tokens) AS mean_tokens,
                   SUM(enforced_blocks) AS enforced_blocks,
                   SUM(guidance_cache_hits) AS guidance_cache_hits
            FROM execution {split_clause}
            GROUP BY graph_version
            ORDER BY graph_version
            """,
            params,
        ).fetchall()
        return [
            {
                "graph_version": r["graph_version"],
                "count": r["count"],
                "mean_score": r["mean_score"],
                "mean_steps": r["mean_steps"],
                "mean_tokens": r["mean_tokens"],
                "enforced_blocks": r["enforced_blocks"],
                "guidance_cache_hits": r["guidance_cache_hits"],
            }
            for r in rows
        ]

    def guidance_cache_get(
        self, graph_version: int, node_id: str, query_hash: str
    ) -> str | None:
        row = self._conn.execute(
            """
            SELECT text FROM guidance_cache
            WHERE graph_version = ? AND node_id = ? AND query_hash = ?
            """,
            (graph_version, node_id, query_hash),
        ).fetchone()
        return None if row is None else str(row["text"])

    def guidance_cache_set(
        self,
        graph_version: int,
        node_id: str,
        query_hash: str,
        text: str,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO guidance_cache (graph_version, node_id, query_hash, text, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(graph_version, node_id, query_hash) DO UPDATE SET text = excluded.text
            """,
            (graph_version, node_id, query_hash, text, utcnow_iso()),
        )
        commit_if_idle(self._conn)

    def vector_search_edges(
        self,
        query_vector: list[float],
        *,
        k: int = 8,
        graph_version: int | None = None,
        index: str = "edge_situation_idx",
    ) -> list[dict[str, Any]]:
        del index  # SQLite uses in-memory cosine over stored embeddings
        if not query_vector:
            return []
        params: list[Any] = []
        version_clause = ""
        if graph_version is not None:
            version_clause = "WHERE version = ?"
            params.append(graph_version)
        rows = self._conn.execute(
            f"SELECT * FROM graph_edge {version_clause}",
            params,
        ).fetchall()
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            emb = json_loads(row["embedding_json"])
            if not emb:
                continue
            score = _cosine(query_vector, emb)
            scored.append(
                (
                    score,
                    {
                        "id": row["edge_id"],
                        "from": row["from_id"],
                        "to": row["to_id"],
                        "relation": row["relation"],
                        "condition": row["condition_text"],
                        "guidance": row["guidance"],
                        "pitfalls": row["pitfalls"],
                        "enforced": bool(row["enforced"]),
                        "graph_version": row["version"],
                        "score": score,
                    },
                )
            )
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:k]]

    def live_meta(self) -> dict[str, Any] | None:
        live = self._conn.execute(
            "SELECT version FROM graph_live WHERE singleton_id = 1"
        ).fetchone()
        if live is None:
            return None
        v = int(live["version"])
        row = self._conn.execute(
            "SELECT * FROM graph_version WHERE version = ?", (v,)
        ).fetchone()
        if row is None:
            return None
        return {
            "id": LIVE_META_ID,
            "version": v,
            "status": row["status"],
            "val_score": row["val_score"],
            "test_score": row["test_score"],
            "train_score": row["train_score"],
            "committed_at": row["committed_at"],
            "notes": row["notes"],
        }

    def mark_version_status(
        self,
        version: int,
        status: str,
        *,
        val_score: float | None = None,
        reason: str | None = None,
    ) -> None:
        fields = ["status = ?"]
        params: list[Any] = [status]
        if val_score is not None:
            fields.append("val_score = ?")
            params.append(val_score)
        if reason is not None:
            fields.append("reason = ?")
            params.append(reason)
        params.append(version)
        self._conn.execute(
            f"UPDATE graph_version SET {', '.join(fields)} WHERE version = ?",
            params,
        )
        commit_if_idle(self._conn)

    def _write_snapshot(self, graph: Graph, version: int) -> None:
        for node in graph.nodes:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO procedure_catalog (procedure_key, kind, label, tool_name)
                VALUES (?, ?, ?, ?)
                """,
                (node.id, node.kind, node.label, node.tool_name),
            )
            self._conn.execute(
                """
                INSERT INTO graph_node (version, node_id, kind, label, tool_name, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    version,
                    node.id,
                    node.kind,
                    node.label,
                    node.tool_name,
                    json.dumps(node.embedding) if node.embedding else None,
                ),
            )
        for edge in graph.edges:
            self._conn.execute(
                """
                INSERT INTO graph_edge (
                    version, edge_id, from_id, relation, to_id,
                    condition_text, guidance, pitfalls, enforced, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version,
                    edge.id,
                    edge.from_id,
                    edge.relation,
                    edge.to_id,
                    edge.condition,
                    edge.guidance,
                    edge.pitfalls,
                    1 if edge.enforced else 0,
                    json.dumps(edge.embedding) if edge.embedding else None,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO transition (
                    graph_version, source_procedure_key, target_procedure_key,
                    relation, condition_text, enforced
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(graph_version, source_procedure_key, target_procedure_key)
                DO UPDATE SET relation=excluded.relation, condition_text=excluded.condition_text,
                              enforced=excluded.enforced
                """,
                (
                    version,
                    edge.from_id,
                    edge.to_id,
                    edge.relation,
                    edge.condition,
                    1 if edge.enforced else 0,
                ),
            )

    def _assert_version_unused(self, version: int) -> None:
        row = self._conn.execute(
            "SELECT 1 FROM graph_version WHERE version = ?", (version,)
        ).fetchone()
        if row is not None:
            raise ValueError(f"version {version} already committed (immutable)")

    def _assert_snapshot_complete(self, graph: Graph, version: int) -> None:
        nodes = self._conn.execute(
            "SELECT COUNT(*) AS c FROM graph_node WHERE version = ?", (version,)
        ).fetchone()["c"]
        edges = self._conn.execute(
            "SELECT COUNT(*) AS c FROM graph_edge WHERE version = ?", (version,)
        ).fetchone()["c"]
        if nodes != len(graph.nodes) or edges != len(graph.edges):
            raise ValueError(
                f"snapshot for version {version} is incomplete: "
                f"wrote {nodes}/{len(graph.nodes)} nodes, {edges}/{len(graph.edges)} edges"
            )

    def _assert_snapshot_matches_summary(
        self, version: int, summary: sqlite3.Row
    ) -> None:
        nodes = self._conn.execute(
            "SELECT COUNT(*) AS c FROM graph_node WHERE version = ?", (version,)
        ).fetchone()["c"]
        edges = self._conn.execute(
            "SELECT COUNT(*) AS c FROM graph_edge WHERE version = ?", (version,)
        ).fetchone()["c"]
        if nodes == 0:
            raise ValueError(f"no snapshot documents for version {version}")
        if summary["node_count"] is not None and nodes != summary["node_count"]:
            raise ValueError(f"node count mismatch for version {version}")
        if summary["edge_count"] is not None and edges != summary["edge_count"]:
            raise ValueError(f"edge count mismatch for version {version}")

    def _rollback_version(self, version: int) -> None:
        with transaction(self._conn):
            self._conn.execute(
                "DELETE FROM graph_node WHERE version = ?", (version,)
            )
            self._conn.execute(
                "DELETE FROM graph_edge WHERE version = ?", (version,)
            )
            self._conn.execute(
                "DELETE FROM transition WHERE graph_version = ?", (version,)
            )
            self._conn.execute(
                "DELETE FROM graph_version WHERE version = ?", (version,)
            )

    def _clear_graph_tables(self) -> None:
        with transaction(self._conn):
            for table in (
                "graph_live",
                "transition",
                "graph_edge",
                "graph_node",
                "graph_version",
                "guidance_cache",
            ):
                self._conn.execute(f"DELETE FROM {table}")

    def _clear_history_tables(self) -> None:
        with transaction(self._conn):
            for table in (
                "enforcer_decision",
                "execution_step",
                "execution",
                "rejected_edit",
                "evolve_round",
            ):
                self._conn.execute(f"DELETE FROM {table}")

    def _summary_from_version(self, version: int) -> VersionSummary:
        row = self._conn.execute(
            "SELECT * FROM graph_version WHERE version = ?", (version,)
        ).fetchone()
        if row is None:
            raise ValueError(f"missing version {version}")
        return self._summary_from_row(row)

    def _summary_from_row(self, row: sqlite3.Row) -> VersionSummary:
        return VersionSummary(
            version=int(row["version"]),
            parent=row["parent"],
            status=row["status"],
            val_score=row["val_score"],
            train_score=row["train_score"],
            test_score=row["test_score"],
            edits=json_loads(row["edits_json"]) or [],
            reason=row["reason"] or "",
            notes=row["notes"] or "",
            node_count=row["node_count"],
            edge_count=row["edge_count"],
            created_at=row["created_at"],
        )


def _node_from_row(row: sqlite3.Row) -> Node:
    return Node(
        id=row["node_id"],
        kind=row["kind"],
        label=row["label"],
        tool_name=row["tool_name"],
        embedding=json_loads(row["embedding_json"]),
        created_at=None,
    )


def _edge_from_row(row: sqlite3.Row) -> Edge:
    return Edge(
        id=row["edge_id"],
        from_id=row["from_id"],
        relation=row["relation"],
        to_id=row["to_id"],
        condition=row["condition_text"] or "",
        guidance=row["guidance"] or "",
        pitfalls=row["pitfalls"] or "",
        enforced=bool(row["enforced"]),
        embedding=json_loads(row["embedding_json"]),
    )


def _execution_to_trace_doc(
    conn: sqlite3.Connection, row: sqlite3.Row
) -> dict[str, Any]:
    eid = int(row["execution_id"])
    steps = conn.execute(
        """
        SELECT step_number, procedure_key, tool_name, args_json, observation, ok,
               harness_block, node_id
        FROM execution_step WHERE execution_id = ? ORDER BY step_number
        """,
        (eid,),
    ).fetchall()
    actions = [
        {
            "t": s["step_number"],
            "node": s["node_id"],
            "tool": s["tool_name"] or s["procedure_key"],
            "args": json_loads(s["args_json"]) or {},
            "ok": bool(s["ok"]),
            "observation": s["observation"] or "",
        }
        for s in steps
    ]
    return {
        "_id": eid,
        "trace_id": str(eid),
        "split": row["split"],
        "task_id": row["task_key"],
        "graph_version": row["graph_version"],
        "round": row["evolve_round"],
        "score": row["score"],
        "steps": row["steps"],
        "tokens": row["tokens"],
        "guidance_cache_hits": row["guidance_cache_hits"],
        "enforced_blocks": row["enforced_blocks"],
        "outcome": row["outcome"],
        "messages": json_loads(row["messages_json"]) or [],
        "actions": actions,
        "created_at": row["started_at"],
    }


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _same_topology(a: Graph, b: Graph) -> bool:
    a_nodes = {n.id for n in a.nodes}
    b_nodes = {n.id for n in b.nodes}
    a_edges = {(e.from_id, e.relation, e.to_id) for e in a.edges}
    b_edges = {(e.from_id, e.relation, e.to_id) for e in b.edges}
    return a_nodes == b_nodes and a_edges == b_edges