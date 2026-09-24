"""MongoDB Atlas-backed immutable graph store."""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel
from pymongo.database import Database

from graph.schema import (
    Edge,
    Graph,
    GraphMeta,
    Node,
    RejectedEdit,
    Trace,
    VersionSummary,
)

LIVE_META_ID = "live"
DB_NAME = "evograph"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _node_doc_id(version: int, node_id: str) -> str:
    return f"{version}:{node_id}"


def _edge_doc_id(version: int, edge_id: str) -> str:
    return f"{version}:{edge_id}"


def _node_to_doc(node: Node, version: int) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "_id": _node_doc_id(version, node.id),
        "id": node.id,
        "kind": node.kind,
        "label": node.label,
        "tool_name": node.tool_name,
        "embedding": node.embedding,
        "created_at": node.created_at or _utcnow().isoformat(),
        "graph_version": version,
    }
    return doc


def _edge_to_doc(edge: Edge, version: int) -> dict[str, Any]:
    return {
        "_id": _edge_doc_id(version, edge.id),
        "id": edge.id,
        "from": edge.from_id,
        "relation": edge.relation,
        "to": edge.to_id,
        "condition": edge.condition,
        "guidance": edge.guidance,
        "pitfalls": edge.pitfalls,
        "enforced": edge.enforced,
        "embedding": edge.embedding,
        "graph_version": version,
    }


def _node_from_doc(doc: dict[str, Any]) -> Node:
    return Node(
        id=doc["id"],
        kind=doc["kind"],
        label=doc["label"],
        tool_name=doc.get("tool_name"),
        embedding=doc.get("embedding"),
        created_at=doc.get("created_at"),
    )


def _edge_from_doc(doc: dict[str, Any]) -> Edge:
    return Edge(
        id=doc.get("id") or str(doc["_id"]),
        from_id=doc["from"],
        relation=doc["relation"],
        to_id=doc["to"],
        condition=doc.get("condition") or "",
        guidance=doc.get("guidance") or "",
        pitfalls=doc.get("pitfalls") or "",
        enforced=bool(doc.get("enforced", False)),
        embedding=doc.get("embedding"),
    )


class GraphStore:
    """Immutable versioned procedural graph persistence.

    Inject a pymongo (or mongomock) ``Database`` for tests. Production
    construction without injection requires ``MONGODB_URI`` — there is no
    silent in-memory fallback.
    """

    def __init__(
        self,
        db: Database | None = None,
        *,
        mongodb_uri: str | None = None,
        database_name: str = DB_NAME,
    ) -> None:
        if db is not None:
            self._db = db
            self._client = None
            return

        uri = mongodb_uri if mongodb_uri is not None else os.environ.get("MONGODB_URI")
        if not uri:
            raise ValueError(
                "MONGODB_URI is required for production GraphStore; "
                "pass db= for tests"
            )
        from pymongo import MongoClient

        self._client = MongoClient(uri)
        self._db = self._client[database_name]

    @property
    def db(self) -> Database:
        return self._db

    def load_live(self) -> Graph:
        meta = self._db["graph_meta"].find_one({"_id": LIVE_META_ID})
        if meta is None:
            raise ValueError("no live graph; seed first")
        return self.load_version(int(meta["version"]))

    def load_version(self, version: int) -> Graph:
        nodes = [
            _node_from_doc(d)
            for d in self._db["nodes"].find({"graph_version": version})
        ]
        edges = [
            _edge_from_doc(d)
            for d in self._db["edges"].find({"graph_version": version})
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
        """Write and promote the initial graph.

        ``reset`` replaces graph collections only. Traces and rejected edits
        survive unless ``reset_history`` is also set.
        """
        if reset_history and not reset:
            raise ValueError("reset_history requires reset=True")

        live = self._db["graph_meta"].find_one({"_id": LIVE_META_ID})
        if live is not None and not reset:
            existing = self.load_version(int(live["version"]))
            if self._same_topology(existing, graph):
                return existing
            raise ValueError(
                "graph already seeded; pass reset=True to overwrite"
            )

        if reset:
            self._clear_graph_collections()
        if reset_history:
            self._clear_history_collections()

        version = graph.version
        label = "seed G0" if version == 0 else f"seed v{version}"
        self.write_candidate_snapshot(
            graph,
            GraphMeta(
                version=version,
                val_score=val_score,
                notes=label,
                reason="seed",
                parent=None,
            ),
        )
        return self.promote_live(version)

    def write_candidate_snapshot(
        self, graph: Graph, meta: GraphMeta
    ) -> VersionSummary:
        """Persist an immutable candidate snapshot without touching live.

        Writes nodes + edges, validates that every document landed, then writes
        the `graph_versions` summary. Any failure rolls the partial snapshot
        back so the version number can be retried. The live pointer is never
        touched here — call :meth:`promote_live` for that.
        """
        version = meta.version
        if version != graph.version:
            raise ValueError("meta.version must match graph.version")
        self._assert_version_unused(version)

        parent = meta.parent
        if parent is None:
            live = self._db["graph_meta"].find_one({"_id": LIVE_META_ID})
            if live is not None:
                parent = int(live["version"])

        created = meta.committed_at or _utcnow()
        created_at = created.isoformat() if isinstance(created, datetime) else created

        try:
            self._write_snapshot(graph, version)
            self._assert_snapshot_complete(graph, version)
            self._db["graph_versions"].insert_one(
                {
                    "_id": version,
                    "parent": parent,
                    "status": meta.status if meta.status != "committed" else "candidate",
                    "val_score": meta.val_score,
                    "train_score": meta.train_score,
                    "test_score": meta.test_score,
                    "edits": meta.edits,
                    "reason": meta.reason or meta.notes,
                    "notes": meta.notes,
                    "node_count": len(graph.nodes),
                    "edge_count": len(graph.edges),
                    "created_at": created_at,
                }
            )
        except Exception:
            self._rollback_version(version)
            raise

        return self._summary_from_doc(
            self._db["graph_versions"].find_one({"_id": version})
        )

    def promote_live(
        self,
        version: int,
        *,
        val_score: float | None = None,
        test_score: float | None = None,
        notes: str | None = None,
    ) -> Graph:
        """Make an already-persisted snapshot the live graph.

        The single-document update of `graph_meta` `{_id: "live"}` is the
        commit barrier: everything before it is validated, and a failure at any
        earlier point leaves the previous live version in place.
        """
        summary_doc = self._db["graph_versions"].find_one({"_id": version})
        if summary_doc is None:
            raise ValueError(f"no snapshot for version {version}; write it first")
        self._assert_snapshot_matches_summary(version, summary_doc)

        resolved_val = (
            val_score if val_score is not None else summary_doc.get("val_score") or 0.0
        )
        resolved_test = (
            test_score if test_score is not None else summary_doc.get("test_score")
        )
        resolved_notes = notes if notes is not None else summary_doc.get("notes") or ""
        now = _utcnow().isoformat()

        self._db["graph_versions"].update_one(
            {"_id": version},
            {
                "$set": {
                    "status": "committed",
                    "val_score": resolved_val,
                    "test_score": resolved_test,
                    "notes": resolved_notes,
                    "committed_at": now,
                }
            },
        )
        # Commit barrier: last write, single document, atomic in Atlas.
        self._db["graph_meta"].replace_one(
            {"_id": LIVE_META_ID},
            {
                "_id": LIVE_META_ID,
                "version": version,
                "val_score": resolved_val,
                "test_score": resolved_test,
                "committed_at": now,
                "notes": resolved_notes,
            },
            upsert=True,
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
        """Persist scores for the current live version without re-promoting.

        Refuses any version that is not the live pointer, so this cannot
        flip ``graph_meta.version``. Status stays ``committed``.
        """
        live = self._db["graph_meta"].find_one({"_id": LIVE_META_ID})
        if live is None:
            raise ValueError("no live graph; seed first")
        live_version = int(live["version"])
        if version != live_version:
            raise ValueError(
                f"update_live_scores cannot change live version "
                f"(requested {version}, live is {live_version})"
            )
        summary_doc = self._db["graph_versions"].find_one({"_id": version})
        if summary_doc is None:
            raise ValueError(f"no snapshot for version {version}")

        version_set: dict[str, Any] = {}
        meta_set: dict[str, Any] = {}
        if val_score is not None:
            version_set["val_score"] = val_score
            meta_set["val_score"] = val_score
        if test_score is not None:
            version_set["test_score"] = test_score
            meta_set["test_score"] = test_score
        if notes is not None:
            version_set["notes"] = notes
            meta_set["notes"] = notes
        if not version_set:
            return
        self._db["graph_versions"].update_one({"_id": version}, {"$set": version_set})
        self._db["graph_meta"].update_one({"_id": LIVE_META_ID}, {"$set": meta_set})

    def commit_snapshot(self, graph: Graph, meta: GraphMeta) -> Graph:
        """Convenience: persist a candidate snapshot and immediately promote it."""
        self.write_candidate_snapshot(graph, meta)
        return self.promote_live(
            meta.version,
            val_score=meta.val_score,
            test_score=meta.test_score,
            notes=meta.notes,
        )

    def list_versions(self) -> list[VersionSummary]:
        rows = list(self._db["graph_versions"].find().sort("_id", 1))
        return [self._summary_from_doc(r) for r in rows]

    def diff_versions(
        self, from_version: int, to_version: int
    ) -> dict[str, list[Node] | list[Edge]]:
        a = self.load_version(from_version)
        b = self.load_version(to_version)
        a_nodes = {n.id: n for n in a.nodes}
        b_nodes = {n.id: n for n in b.nodes}
        a_edges = {(e.from_id, e.relation, e.to_id): e for e in a.edges}
        b_edges = {(e.from_id, e.relation, e.to_id): e for e in b.edges}

        added_nodes = [b_nodes[i] for i in b_nodes.keys() - a_nodes.keys()]
        removed_nodes = [a_nodes[i] for i in a_nodes.keys() - b_nodes.keys()]
        added_edges = [b_edges[k] for k in b_edges.keys() - a_edges.keys()]
        removed_edges = [a_edges[k] for k in a_edges.keys() - b_edges.keys()]
        return {
            "added_nodes": added_nodes,
            "removed_nodes": removed_nodes,
            "added_edges": added_edges,
            "removed_edges": removed_edges,
        }

    def persist_trace(self, trace: Trace | Mapping[str, Any]) -> Any:
        doc = self._record_to_doc(trace, Trace)
        result = self._db["traces"].insert_one(doc)
        return result.inserted_id

    def list_traces(
        self,
        *,
        split: str | None = None,
        graph_version: int | None = None,
        task_id: str | None = None,
        as_models: bool = False,
    ) -> list[dict[str, Any]] | list[Trace]:
        query: dict[str, Any] = {}
        if split is not None:
            query["split"] = split
        if graph_version is not None:
            query["graph_version"] = graph_version
        if task_id is not None:
            query["task_id"] = task_id
        docs = list(self._db["traces"].find(query))
        if not as_models:
            return docs
        return [Trace(**{k: v for k, v in d.items() if k != "_id"}) for d in docs]

    def persist_rejected_edit(self, edit: RejectedEdit | Mapping[str, Any]) -> Any:
        doc = self._record_to_doc(edit, RejectedEdit)
        result = self._db["rejected_edits"].insert_one(doc)
        return result.inserted_id

    def list_rejected_edits(
        self, *, as_models: bool = False
    ) -> list[dict[str, Any]] | list[RejectedEdit]:
        docs = list(self._db["rejected_edits"].find())
        if not as_models:
            return docs
        return [
            RejectedEdit(**{k: v for k, v in d.items() if k != "_id"}) for d in docs
        ]

    def aggregate_metrics(
        self, *, split: str | None = None
    ) -> list[dict[str, Any]]:
        """Aggregate trace scores by graph_version (hook for later dashboards)."""
        match: dict[str, Any] = {}
        if split is not None:
            match["split"] = split
        pipeline: list[dict[str, Any]] = []
        if match:
            pipeline.append({"$match": match})
        pipeline.extend(
            [
                {
                    "$group": {
                        "_id": "$graph_version",
                        "count": {"$sum": 1},
                        "mean_score": {"$avg": "$score"},
                        "mean_steps": {"$avg": "$steps"},
                        "mean_tokens": {"$avg": "$tokens"},
                        "enforced_blocks": {"$sum": "$enforced_blocks"},
                        "guidance_cache_hits": {"$sum": "$guidance_cache_hits"},
                    }
                },
                {"$sort": {"_id": 1}},
            ]
        )
        rows = list(self._db["traces"].aggregate(pipeline))
        return [
            {
                "graph_version": r["_id"],
                "count": r["count"],
                "mean_score": r["mean_score"],
                "mean_steps": r.get("mean_steps"),
                "mean_tokens": r.get("mean_tokens"),
                "enforced_blocks": r.get("enforced_blocks"),
                "guidance_cache_hits": r.get("guidance_cache_hits"),
            }
            for r in rows
        ]

    def vector_search_edges(
        self,
        query_vector: list[float],
        *,
        k: int = 8,
        graph_version: int | None = None,
        index: str = "edge_situation_idx",
    ) -> list[dict[str, Any]]:
        """Atlas Vector Search on ``edges.embedding`` (PLAN §4).

        Returns hit docs with ``from`` / ``to`` / ``score``. Degrades to ``[]``
        when the Atlas index is missing (local mongomock / CI). Callers should
        fall back to in-memory cosine or exact match via ``localize``.
        """
        if not query_vector:
            return []
        version_filter: dict[str, Any] = {}
        if graph_version is not None:
            version_filter = {
                "graph_version": {"$eq": graph_version},
            }
        pipeline: list[dict[str, Any]] = [
            {
                "$vectorSearch": {
                    "index": index,
                    "path": "embedding",
                    "queryVector": query_vector,
                    "numCandidates": max(k * 10, 50),
                    "limit": k,
                    **({"filter": version_filter} if version_filter else {}),
                }
            },
            {
                "$project": {
                    "_id": 1,
                    "id": 1,
                    "from": 1,
                    "to": 1,
                    "relation": 1,
                    "condition": 1,
                    "guidance": 1,
                    "pitfalls": 1,
                    "enforced": 1,
                    "graph_version": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]
        try:
            return list(self._db["edges"].aggregate(pipeline))
        except Exception:
            # mongomock / missing index / unsupported operator
            return []

    def _write_snapshot(self, graph: Graph, version: int) -> None:
        node_docs = [_node_to_doc(n, version) for n in graph.nodes]
        edge_docs = [_edge_to_doc(e, version) for e in graph.edges]
        if node_docs:
            self._db["nodes"].insert_many(node_docs)
        if edge_docs:
            self._db["edges"].insert_many(edge_docs)

    def _assert_version_unused(self, version: int) -> None:
        if (
            self._db["nodes"].find_one({"graph_version": version}) is not None
            or self._db["edges"].find_one({"graph_version": version}) is not None
            or self._db["graph_versions"].find_one({"_id": version}) is not None
        ):
            raise ValueError(f"version {version} already exists (immutable)")

    def _assert_snapshot_complete(self, graph: Graph, version: int) -> None:
        nodes = self._db["nodes"].count_documents({"graph_version": version})
        edges = self._db["edges"].count_documents({"graph_version": version})
        if nodes != len(graph.nodes) or edges != len(graph.edges):
            raise ValueError(
                f"snapshot for version {version} is incomplete: "
                f"wrote {nodes}/{len(graph.nodes)} nodes, "
                f"{edges}/{len(graph.edges)} edges"
            )

    def _assert_snapshot_matches_summary(
        self, version: int, summary_doc: Mapping[str, Any]
    ) -> None:
        nodes = self._db["nodes"].count_documents({"graph_version": version})
        edges = self._db["edges"].count_documents({"graph_version": version})
        if nodes == 0:
            raise ValueError(f"no snapshot documents for version {version}")
        expected_nodes = summary_doc.get("node_count")
        expected_edges = summary_doc.get("edge_count")
        if (expected_nodes is not None and nodes != expected_nodes) or (
            expected_edges is not None and edges != expected_edges
        ):
            raise ValueError(
                f"snapshot for version {version} is incomplete: "
                f"found {nodes}/{expected_nodes} nodes, {edges}/{expected_edges} edges"
            )

    def _rollback_version(self, version: int) -> None:
        self._db["nodes"].delete_many({"graph_version": version})
        self._db["edges"].delete_many({"graph_version": version})
        self._db["graph_versions"].delete_one({"_id": version})

    def _clear_graph_collections(self) -> None:
        self._db["nodes"].delete_many({})
        self._db["edges"].delete_many({})
        self._db["graph_meta"].delete_many({})
        self._db["graph_versions"].delete_many({})

    def _clear_history_collections(self) -> None:
        """Drop traces and rejection memory. Only on an explicit opt-in."""
        self._db["traces"].delete_many({})
        self._db["rejected_edits"].delete_many({})

    @staticmethod
    def _summary_from_doc(doc: Mapping[str, Any]) -> VersionSummary:
        return VersionSummary(
            version=int(doc["_id"]),
            parent=doc.get("parent"),
            status=doc.get("status") or "committed",
            val_score=doc.get("val_score"),
            train_score=doc.get("train_score"),
            test_score=doc.get("test_score"),
            edits=doc.get("edits") or [],
            reason=doc.get("reason") or "",
            notes=doc.get("notes") or "",
            node_count=doc.get("node_count"),
            edge_count=doc.get("edge_count"),
            created_at=doc.get("created_at"),
        )

    @staticmethod
    def _record_to_doc(
        record: BaseModel | Mapping[str, Any],
        model: type[BaseModel],
    ) -> dict[str, Any]:
        """Accept a Pydantic model or a raw mapping; validate either way."""
        validated = record if isinstance(record, model) else model(**dict(record))
        doc = validated.model_dump()
        created_at = doc.get("created_at")
        if created_at is None:
            doc["created_at"] = _utcnow().isoformat()
        elif isinstance(created_at, datetime):
            doc["created_at"] = created_at.isoformat()
        return doc

    @staticmethod
    def _same_topology(a: Graph, b: Graph) -> bool:
        a_nodes = {n.id for n in a.nodes}
        b_nodes = {n.id for n in b.nodes}
        a_edges = {(e.from_id, e.relation, e.to_id) for e in a.edges}
        b_edges = {(e.from_id, e.relation, e.to_id) for e in b.edges}
        return a_nodes == b_nodes and a_edges == b_edges
