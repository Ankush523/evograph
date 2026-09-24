"""Embedding clients for situation / edge / node vectors (Task 3)."""

from __future__ import annotations

import hashlib
import os
import struct
from typing import Protocol, runtime_checkable

from graph.schema import Edge, Graph, Node


@runtime_checkable
class Embedder(Protocol):
    """Embedding provider. Production: OpenAI-compatible. Tests: StubEmbedder."""

    @property
    def dimensions(self) -> int: ...

    def embed(self, texts: str | list[str]) -> list[list[float]]: ...


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def edge_embedding_text(edge: Edge) -> str:
    """Text embedded for an edge (PLAN §4)."""
    return " | ".join(
        [
            edge.condition or "",
            edge.guidance or "",
            edge.pitfalls or "",
            edge.from_id,
            edge.to_id,
        ]
    )


def node_embedding_text(node: Node) -> str:
    parts = [node.id, node.label]
    if node.tool_name:
        parts.append(node.tool_name)
    return " | ".join(parts)


class StubEmbedder:
    """Deterministic, injectable embedder for unit tests (no network)."""

    def __init__(
        self,
        mapping: dict[str, list[float]] | None = None,
        *,
        dim: int = 8,
    ) -> None:
        self._mapping = dict(mapping or {})
        self._dim = dim

    @property
    def dimensions(self) -> int:
        return self._dim

    def embed(self, texts: str | list[str]) -> list[list[float]]:
        if isinstance(texts, str):
            texts = [texts]
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        if text in self._mapping:
            vec = list(self._mapping[text])
            if len(vec) != self._dim:
                # Allow mapped vectors of other dims (tests pin exact match).
                return vec
            return vec
        return _hash_vector(text, self._dim)


def _hash_vector(text: str, dim: int) -> list[float]:
    """Stable pseudo-random unit-ish vector from text (no crypto intent)."""
    out: list[float] = []
    seed = text.encode("utf-8")
    counter = 0
    while len(out) < dim:
        digest = hashlib.sha256(seed + counter.to_bytes(4, "little")).digest()
        for i in range(0, len(digest) - 3, 4):
            if len(out) >= dim:
                break
            (val,) = struct.unpack_from("<I", digest, i)
            out.append((val / 0xFFFFFFFF) * 2.0 - 1.0)
        counter += 1
    # L2 normalize for stable cosine
    norm = sum(x * x for x in out) ** 0.5
    if norm == 0.0:
        return out
    return [x / norm for x in out]


class OpenAIEmbedder:
    """OpenAI-compatible embeddings API (production)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        dimensions: int | None = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY is required for OpenAIEmbedder")
        self._model = model or os.environ.get(
            "EMBEDDING_MODEL", "text-embedding-3-small"
        )
        self._dimensions = dimensions
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "openai package is required for OpenAIEmbedder; "
                "pip install openai"
            ) from exc
        kwargs: dict[str, str] = {"api_key": key}
        url = base_url or os.environ.get("OPENAI_BASE_URL")
        if url:
            kwargs["base_url"] = url
        self._client = OpenAI(**kwargs)

    @property
    def dimensions(self) -> int:
        if self._dimensions is not None:
            return self._dimensions
        # text-embedding-3-small default
        return 1536

    def embed(self, texts: str | list[str]) -> list[list[float]]:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return []
        kwargs: dict[str, object] = {"model": self._model, "input": texts}
        if self._dimensions is not None:
            kwargs["dimensions"] = self._dimensions
        response = self._client.embeddings.create(**kwargs)
        by_index = {item.index: item.embedding for item in response.data}
        return [list(by_index[i]) for i in range(len(texts))]


def get_embedder() -> Embedder:
    """Factory from env. Default OpenAI-compatible provider."""
    provider = (os.environ.get("EMBEDDING_PROVIDER") or "openai").lower()
    if provider in {"openai", "openai-compatible"}:
        return OpenAIEmbedder()
    if provider in {"stub", "hash", "test"}:
        dim = int(os.environ.get("EMBEDDING_DIM", "8"))
        return StubEmbedder(dim=dim)
    raise ValueError(f"unknown EMBEDDING_PROVIDER: {provider}")


def prepare_graph_embeddings(graph: Graph, embedder: Embedder) -> Graph:
    """Return a copy of ``graph`` with missing node/edge embeddings filled.

    Integration seam for snapshot persistence: call before
    ``GraphStore.write_candidate_snapshot`` / ``commit_snapshot``. Does not
    call the store itself.
    """
    edge_texts: list[str] = []
    edge_need_idx: list[int] = []
    for i, edge in enumerate(graph.edges):
        if edge.embedding is None:
            edge_need_idx.append(i)
            edge_texts.append(edge_embedding_text(edge))

    node_texts: list[str] = []
    node_need_idx: list[int] = []
    for i, node in enumerate(graph.nodes):
        if node.embedding is None and node.kind == "tool":
            node_need_idx.append(i)
            node_texts.append(node_embedding_text(node))

    edge_vecs = embedder.embed(edge_texts) if edge_texts else []
    node_vecs = embedder.embed(node_texts) if node_texts else []

    new_edges = list(graph.edges)
    for local_i, edge_i in enumerate(edge_need_idx):
        new_edges[edge_i] = new_edges[edge_i].model_copy(
            update={"embedding": edge_vecs[local_i]}
        )

    new_nodes = list(graph.nodes)
    for local_i, node_i in enumerate(node_need_idx):
        new_nodes[node_i] = new_nodes[node_i].model_copy(
            update={"embedding": node_vecs[local_i]}
        )

    return Graph(version=graph.version, nodes=new_nodes, edges=new_edges)
