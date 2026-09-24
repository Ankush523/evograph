"use client";

import type { GraphEdge, GraphNode } from "@/lib/api";

type Props = {
  nodes: GraphNode[];
  edges: GraphEdge[];
  highlightNode?: string | null;
};

export function GraphView({ nodes, edges, highlightNode }: Props) {
  const positions = layout(nodes, edges);

  const width = 640;
  const height = 420;

  return (
    <svg viewBox={`0 0 ${width} ${height}`} width="100%" height={height} role="img">
      <rect width={width} height={height} fill="#0b0f14" rx={8} />
      {edges.map((e) => {
        const a = positions[e.from];
        const b = positions[e.to];
        if (!a || !b) return null;
        const stroke = e.enforced ? "#ef4444" : "#334155";
        return (
          <g key={e.id}>
            <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={stroke} strokeWidth={e.enforced ? 2.5 : 1.5} />
            <text
              x={(a.x + b.x) / 2}
              y={(a.y + b.y) / 2 - 6}
              fill="#64748b"
              fontSize={10}
              textAnchor="middle"
            >
              {e.relation}
            </text>
          </g>
        );
      })}
      {nodes.map((n) => {
        const p = positions[n.id];
        if (!p) return null;
        const active = highlightNode === n.id;
        return (
          <g key={n.id}>
            <circle
              cx={p.x}
              cy={p.y}
              r={active ? 22 : 18}
              fill={active ? "#1d4ed8" : "#1e293b"}
              stroke={active ? "#60a5fa" : "#475569"}
              strokeWidth={2}
            />
            <text x={p.x} y={p.y + 34} fill="#94a3b8" fontSize={10} textAnchor="middle">
              {n.id}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function layout(
  nodes: GraphNode[],
  edges: GraphEdge[],
): Record<string, { x: number; y: number }> {
  const order = topological(nodes, edges);
  const pos: Record<string, { x: number; y: number }> = {};
  const cols = Math.max(3, Math.ceil(Math.sqrt(order.length)));
  order.forEach((id, i) => {
    const row = Math.floor(i / cols);
    const col = i % cols;
    pos[id] = { x: 80 + col * 140, y: 60 + row * 90 };
  });
  return pos;
}

function topological(nodes: GraphNode[], edges: GraphEdge[]): string[] {
  const ids = nodes.map((n) => n.id);
  const indeg = new Map(ids.map((id) => [id, 0]));
  for (const e of edges) {
    indeg.set(e.to, (indeg.get(e.to) || 0) + 1);
  }
  const q = ids.filter((id) => (indeg.get(id) || 0) === 0);
  const out: string[] = [];
  const adj = new Map<string, string[]>();
  for (const e of edges) {
    adj.set(e.from, [...(adj.get(e.from) || []), e.to]);
  }
  while (q.length) {
    const u = q.shift()!;
    out.push(u);
    for (const v of adj.get(u) || []) {
      indeg.set(v, (indeg.get(v) || 0) - 1);
      if ((indeg.get(v) || 0) === 0) q.push(v);
    }
  }
  for (const id of ids) {
    if (!out.includes(id)) out.push(id);
  }
  return out;
}
