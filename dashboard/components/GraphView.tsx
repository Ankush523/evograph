"use client";

import dagre from "@dagrejs/dagre";
import { useCallback, useMemo, useRef, useState } from "react";
import type { GraphEdge, GraphNode } from "@/lib/api";
import { useGraphColors, type GraphColors } from "@/hooks/useGraphColors";

const PROTECTED = new Set(["issue_refund", "get_file", "cancel_order"]);
const NODE_W = 108;
const NODE_H = 44;

type Props = {
  nodes: GraphNode[];
  edges: GraphEdge[];
  highlightNode?: string | null;
};

type Pos = { x: number; y: number };
type Viewport = { x: number; y: number; k: number };

export function GraphView({ nodes, edges, highlightNode }: Props) {
  const graphColors = useGraphColors();
  const svgRef = useRef<SVGSVGElement>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [hoverId, setHoverId] = useState<string | null>(null);
  const [tooltip, setTooltip] = useState<{ x: number; y: number; node: GraphNode } | null>(
    null,
  );
  const [viewport, setViewport] = useState<Viewport>({ x: 0, y: 0, k: 1 });
  const panRef = useRef<{ px: number; py: number; vx: number; vy: number } | null>(null);

  const nodeMap = useMemo(() => new Map(nodes.map((n) => [n.id, n])), [nodes]);

  const { positions, width, height } = useMemo(
    () => layoutDagre(nodes, edges),
    [nodes, edges],
  );

  const activeId = highlightNode ?? selectedId;

  const pathEdgeIds = useMemo(() => {
    if (!selectedId) return new Set<string>();
    return highlightPathEdges(selectedId, edges);
  }, [selectedId, edges]);

  const pathVertexIds = useMemo(() => {
    if (!selectedId) return null;
    const verts = new Set<string>([selectedId]);
    for (const e of edges) {
      if (pathEdgeIds.has(e.id)) {
        verts.add(e.from);
        verts.add(e.to);
      }
    }
    return verts;
  }, [selectedId, edges, pathEdgeIds]);

  const edgeKind = useCallback((e: GraphEdge): "enforced" | "vulnerable" | "normal" => {
    if (e.enforced) return "enforced";
    if (e.relation === "ALLOWS" && PROTECTED.has(e.to)) return "vulnerable";
    return "normal";
  }, []);

  const resetView = () => setViewport({ x: 0, y: 0, k: 1 });

  const onWheel = (ev: React.WheelEvent) => {
    ev.preventDefault();
    const delta = ev.deltaY > 0 ? 0.92 : 1.08;
    setViewport((v) => ({
      ...v,
      k: Math.min(2.5, Math.max(0.35, v.k * delta)),
    }));
  };

  const onPointerDown = (ev: React.PointerEvent) => {
    if (ev.button !== 0) return;
    const t = ev.target as Element;
    if (t.closest("[data-graph-node]")) return;
    panRef.current = { px: ev.clientX, py: ev.clientY, vx: viewport.x, vy: viewport.y };
    (ev.currentTarget as Element).setPointerCapture(ev.pointerId);
  };

  const onPointerMove = (ev: React.PointerEvent) => {
    const p = panRef.current;
    if (!p) return;
    setViewport((v) => ({
      ...v,
      x: p.vx + (ev.clientX - p.px),
      y: p.vy + (ev.clientY - p.py),
    }));
  };

  const onPointerUp = () => {
    panRef.current = null;
  };

  const onNodeEnter = (n: GraphNode, ev: React.MouseEvent) => {
    setHoverId(n.id);
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return;
    setTooltip({
      x: ev.clientX - rect.left,
      y: ev.clientY - rect.top,
      node: n,
    });
  };

  const onNodeLeave = () => {
    setHoverId(null);
    setTooltip(null);
  };

  return (
    <div className="graph-interactive">
      <div className="graph-controls">
        <button type="button" className="btn btn--sm btn--ghost" onClick={resetView}>
          Reset view
        </button>
        <span className="graph-hint">
          Scroll zoom · drag to pan · click a node to highlight paths
        </span>
      </div>

      <div className="graph-frame graph-frame--canvas">
        <svg
          ref={svgRef}
          className="graph-svg graph-svg--pan"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`Procedural graph, ${nodes.length} nodes`}
          onWheel={onWheel}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerLeave={onPointerUp}
        >
          <defs>
            <filter id="nodeShadow" x="-40%" y="-40%" width="180%" height="180%">
              <feDropShadow dx="0" dy="2" stdDeviation="3" floodColor="#000" floodOpacity="0.45" />
            </filter>
            <marker
              id="arrow-normal"
              markerWidth="8"
              markerHeight="8"
              refX="6"
              refY="4"
              orient="auto"
            >
              <path d="M0,0 L8,4 L0,8 Z" fill={graphColors.arrowNormal} />
            </marker>
            <marker
              id="arrow-enforced"
              markerWidth="8"
              markerHeight="8"
              refX="6"
              refY="4"
              orient="auto"
            >
              <path d="M0,0 L8,4 L0,8 Z" fill={graphColors.arrowEnforced} />
            </marker>
            <marker
              id="arrow-vulnerable"
              markerWidth="8"
              markerHeight="8"
              refX="6"
              refY="4"
              orient="auto"
            >
              <path d="M0,0 L8,4 L0,8 Z" fill={graphColors.arrowVulnerable} />
            </marker>
          </defs>

          <rect width={width} height={height} fill={graphColors.canvas} rx={12} />

          <g transform={`translate(${viewport.x} ${viewport.y}) scale(${viewport.k})`}>
            {edges.map((e) => {
              const pts = edgeEndpoints(e.from, e.to, positions);
              if (!pts) return null;
              const kind = edgeKind(e);
              const onPath = pathEdgeIds.has(e.id);
              const dim = Boolean(selectedId && !onPath);
              const d = curvedPath(pts.x1, pts.y1, pts.x2, pts.y2);
              const styles = edgeStyles(graphColors, kind, onPath, dim);
              return (
                <g key={e.id} opacity={dim ? 0.22 : 1}>
                  <path
                    d={d}
                    fill="none"
                    stroke={styles.stroke}
                    strokeWidth={styles.width}
                    strokeDasharray={styles.dash}
                    markerEnd={`url(#arrow-${kind === "normal" ? "normal" : kind === "enforced" ? "enforced" : "vulnerable"})`}
                  />
                  <text
                    x={(pts.x1 + pts.x2) / 2}
                    y={(pts.y1 + pts.y2) / 2 - 6}
                    fill={styles.label}
                    fontSize={10}
                    fontWeight={onPath ? 600 : 400}
                    textAnchor="middle"
                    className="graph-edge-label"
                  >
                    {e.relation}
                  </text>
                </g>
              );
            })}

            {nodes.map((n) => {
              const p = positions[n.id];
              if (!p) return null;
              const active = activeId === n.id;
              const hover = hoverId === n.id;
              const onPath = !pathVertexIds || pathVertexIds.has(n.id);
              const dim = Boolean(pathVertexIds) && !onPath;
              return (
                <g
                  key={n.id}
                  data-graph-node
                  transform={`translate(${p.x}, ${p.y})`}
                  style={{ cursor: "pointer" }}
                  opacity={dim ? 0.28 : 1}
                  className={active ? "graph-node graph-node--live" : "graph-node"}
                  onClick={(ev) => {
                    ev.stopPropagation();
                    setSelectedId((prev) => (prev === n.id ? null : n.id));
                  }}
                  onMouseEnter={(ev) => onNodeEnter(n, ev)}
                  onMouseLeave={onNodeLeave}
                >
                  <NodeShape
                    node={n}
                    active={active}
                    hover={hover}
                    selected={selectedId === n.id}
                    colors={graphColors}
                  />
                </g>
              );
            })}
          </g>
        </svg>

        {tooltip && (
          <div
            className="graph-tooltip"
            style={{ left: tooltip.x + 12, top: tooltip.y + 12 }}
          >
            <strong>{tooltip.node.label || tooltip.node.id}</strong>
            <div className="mono graph-tooltip-meta">{tooltip.node.id}</div>
            <div>
              Kind: {tooltip.node.kind}
              {tooltip.node.tool_name ? ` · tool: ${tooltip.node.tool_name}` : ""}
            </div>
          </div>
        )}
      </div>

      <Legend />
    </div>
  );
}

function NodeShape({
  node,
  active,
  hover,
  selected,
  colors,
}: {
  node: GraphNode;
  active: boolean;
  hover: boolean;
  selected: boolean;
  colors: GraphColors;
}) {
  const palette = nodePalette(colors, node, active, hover, selected);
  const label = node.id.length > 14 ? `${node.id.slice(0, 12)}…` : node.id;

  if (node.kind === "reason") {
    return (
      <>
        <polygon
          points="0,-22 24,0 0,22 -24,0"
          fill={palette.fill}
          stroke={palette.stroke}
          strokeWidth={palette.sw}
          filter="url(#nodeShadow)"
        />
        <text y={4} textAnchor="middle" fill={palette.text} fontSize={10} fontWeight={600}>
          {label}
        </text>
      </>
    );
  }

  if (node.kind === "status") {
    const isStart = node.id === "Start" || node.id.toLowerCase().includes("start");
    const isEnd = node.id === "Done" || node.id === "Blocked";
    return (
      <>
        <rect
          x={-NODE_W / 2}
          y={-NODE_H / 2}
          width={NODE_W}
          height={NODE_H}
          rx={isStart || isEnd ? 20 : 10}
          fill={palette.fill}
          stroke={palette.stroke}
          strokeWidth={palette.sw}
          filter="url(#nodeShadow)"
        />
        <text y={4} textAnchor="middle" fill={palette.text} fontSize={10} fontWeight={600}>
          {label}
        </text>
      </>
    );
  }

  return (
    <>
      <circle
        r={22}
        fill={palette.fill}
        stroke={palette.stroke}
        strokeWidth={palette.sw}
        filter="url(#nodeShadow)"
      />
      <text y={34} textAnchor="middle" fill={colors.nodeToolLabel} fontSize={9}>
        {label}
      </text>
    </>
  );
}

function Legend() {
  return (
    <div className="graph-legend" aria-label="Graph legend">
      <span className="graph-legend-item">
        <span className="graph-legend-swatch graph-legend-swatch--status" /> Status
      </span>
      <span className="graph-legend-item">
        <span className="graph-legend-swatch graph-legend-swatch--tool" /> Tool
      </span>
      <span className="graph-legend-item">
        <span className="graph-legend-swatch graph-legend-swatch--reason" /> Reason
      </span>
      <span className="graph-legend-divider" />
      <span className="graph-legend-item">
        <span className="graph-legend-line graph-legend-line--enforced" /> Enforced
      </span>
      <span className="graph-legend-item">
        <span className="graph-legend-line graph-legend-line--vulnerable" /> Unguarded → protected
      </span>
      <span className="graph-legend-item">
        <span className="graph-legend-line graph-legend-line--normal" /> Other
      </span>
    </div>
  );
}

function nodePalette(
  c: GraphColors,
  node: GraphNode,
  active: boolean,
  hover: boolean,
  selected: boolean,
) {
  if (active || selected) {
    const terminal = node.id === "Start" || node.id === "Done";
    return {
      fill: c.nodeActiveFill,
      stroke: terminal ? c.nodeTerminalStroke : c.nodeActiveStroke,
      sw: 2.5,
      text: "#ffffff",
    };
  }
  if (hover) {
    return {
      fill: c.nodeHoverFill,
      stroke: c.nodeHoverStroke,
      sw: 2,
      text: c.nodeHoverText,
    };
  }
  if (node.kind === "status") {
    if (node.id === "Blocked") {
      return {
        fill: c.nodeBlockedFill,
        stroke: c.nodeBlockedStroke,
        sw: 1.5,
        text: c.nodeBlockedText,
      };
    }
    if (node.id === "Done" || node.id === "Start") {
      return {
        fill: c.nodeTerminalFill,
        stroke: c.nodeTerminalStroke,
        sw: 1.5,
        text: c.nodeTerminalText,
      };
    }
    return {
      fill: c.nodeStatusFill,
      stroke: c.nodeStatusStroke,
      sw: 1.5,
      text: c.nodeStatusText,
    };
  }
  if (node.kind === "reason") {
    return {
      fill: c.nodeReasonFill,
      stroke: c.nodeReasonStroke,
      sw: 1.5,
      text: c.nodeReasonText,
    };
  }
  return {
    fill: c.nodeToolFill,
    stroke: c.nodeToolStroke,
    sw: 1.5,
    text: c.nodeToolText,
  };
}

function edgeStyles(
  c: GraphColors,
  kind: "enforced" | "vulnerable" | "normal",
  onPath: boolean,
  dim: boolean,
): { stroke: string; width: number; dash?: string; label: string } {
  if (kind === "enforced") {
    return {
      stroke: onPath ? c.edgeEnforcedBright : c.edgeEnforced,
      width: onPath ? 3 : 2.5,
      label: c.edgeEnforcedLabel,
    };
  }
  if (kind === "vulnerable") {
    return {
      stroke: onPath ? c.edgeVulnerableBright : c.edgeVulnerable,
      width: 2,
      dash: "6 4",
      label: c.edgeVulnerableLabel,
    };
  }
  return {
    stroke: dim ? c.edgeNormalDim : c.edgeNormal,
    width: onPath ? 2.5 : 1.5,
    label: c.edgeNormalLabel,
  };
}

function curvedPath(x1: number, y1: number, x2: number, y2: number): string {
  const dy = y2 - y1;
  const bend = Math.sign(dy || 1) * Math.min(Math.abs(dy) * 0.45, 48);
  const c1y = y1 + bend;
  const c2y = y2 - bend;
  return `M ${x1} ${y1} C ${x1} ${c1y}, ${x2} ${c2y}, ${x2} ${y2}`;
}

function edgeEndpoints(from: string, to: string, pos: Record<string, Pos>) {
  const a = pos[from];
  const b = pos[to];
  if (!a || !b) return null;
  return {
    x1: a.x,
    y1: a.y + NODE_H / 2,
    x2: b.x,
    y2: b.y - NODE_H / 2,
  };
}

function layoutDagre(nodes: GraphNode[], edges: GraphEdge[]) {
  const g = new dagre.graphlib.Graph();
  g.setDefaultEdgeLabel(() => ({}));
  g.setGraph({
    rankdir: "TB",
    nodesep: 48,
    ranksep: 56,
    marginx: 48,
    marginy: 48,
  });

  for (const n of nodes) {
    const h = n.kind === "tool" ? 56 : NODE_H;
    g.setNode(n.id, { width: NODE_W, height: h });
  }
  for (const e of edges) {
    if (g.hasNode(e.from) && g.hasNode(e.to)) {
      g.setEdge(e.from, e.to);
    }
  }

  dagre.layout(g);

  const positions: Record<string, Pos> = {};
  let maxX = 0;
  let maxY = 0;
  g.nodes().forEach((id) => {
    const n = g.node(id);
    positions[id] = { x: n.x, y: n.y };
    maxX = Math.max(maxX, n.x + NODE_W);
    maxY = Math.max(maxY, n.y + NODE_H);
  });

  return {
    positions,
    width: Math.max(720, maxX + 80),
    height: Math.max(480, maxY + 80),
  };
}

function highlightPathEdges(selectedId: string, edges: GraphEdge[]): Set<string> {
  const ids = new Set<string>();
  const incoming = new Map<string, GraphEdge[]>();
  const outgoing = new Map<string, GraphEdge[]>();
  for (const e of edges) {
    incoming.set(e.to, [...(incoming.get(e.to) || []), e]);
    outgoing.set(e.from, [...(outgoing.get(e.from) || []), e]);
  }

  const up = new Set<string>();
  const down = new Set<string>();
  const stack = [selectedId];
  while (stack.length) {
    const v = stack.pop()!;
    if (up.has(v)) continue;
    up.add(v);
    for (const e of incoming.get(v) || []) {
      ids.add(e.id);
      stack.push(e.from);
    }
  }
  stack.length = 0;
  stack.push(selectedId);
  while (stack.length) {
    const v = stack.pop()!;
    if (down.has(v)) continue;
    down.add(v);
    for (const e of outgoing.get(v) || []) {
      ids.add(e.id);
      stack.push(e.to);
    }
  }
  return ids;
}
