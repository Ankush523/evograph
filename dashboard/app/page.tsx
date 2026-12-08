"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { GraphView } from "@/components/GraphView";
import { AnalyticsPanel } from "@/components/AnalyticsPanel";
import { MetricsPanel } from "@/components/MetricsPanel";
import { TracePanel } from "@/components/TracePanel";
import {
  evolveRound,
  fetchGraph,
  fetchMetrics,
  fetchTraces,
  fetchVersions,
  liveWsUrl,
  runTask,
  type GraphEdge,
  type GraphPayload,
  type MetricsPayload,
} from "@/lib/api";

const DEMO_TASK = "test-refund-001";

export default function HomePage() {
  const [graph, setGraph] = useState<GraphPayload | null>(null);
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [versions, setVersions] = useState<
    Array<{ version: number; status: string; val_score?: number; test_score?: number }>
  >([]);
  const [selectedVersion, setSelectedVersion] = useState<number | null>(null);
  const [highlightNode, setHighlightNode] = useState<string | null>(null);
  const [trace, setTrace] = useState<Record<string, unknown> | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<GraphEdge | null>(null);
  const [log, setLog] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [analyticsTick, setAnalyticsTick] = useState(0);

  const refresh = useCallback(async (version?: number | null) => {
    const v = version ?? selectedVersion ?? undefined;
    const [g, m, vers] = await Promise.all([
      fetchGraph(v ?? undefined),
      fetchMetrics(),
      fetchVersions(),
    ]);
    setGraph(g);
    setMetrics(m);
    setVersions(vers);
    if (selectedVersion == null && g.version != null) setSelectedVersion(g.version);
  }, [selectedVersion]);

  useEffect(() => {
    refresh(null).catch((e) => pushLog(String(e)));
  }, [refresh]);

  useEffect(() => {
    if (selectedVersion == null) return;
    fetchGraph(selectedVersion)
      .then(setGraph)
      .catch((e) => pushLog(String(e)));
  }, [selectedVersion]);

  useEffect(() => {
    const ws = new WebSocket(liveWsUrl());
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        pushLog(`${msg.type}: ${JSON.stringify(msg).slice(0, 120)}`);
        if (msg.type === "step" && msg.node) setHighlightNode(msg.node);
        if (msg.type === "score") refresh(null);
        if (msg.type === "committed") {
          refresh(null);
          setSelectedEdge(null);
        }
      } catch {
        /* ignore */
      }
    };
    const ping = setInterval(() => ws.readyState === 1 && ws.send("ping"), 15000);
    return () => {
      clearInterval(ping);
      ws.close();
    };
  }, [refresh]);

  function pushLog(line: string) {
    setLog((prev) => [line, ...prev].slice(0, 40));
  }

  async function onRunDemo() {
    setBusy(true);
    try {
      const result = await runTask(DEMO_TASK);
      pushLog(`run ${DEMO_TASK} score=${result.score}`);
      const tr = await fetchTraces(DEMO_TASK);
      setTrace(tr.traces[tr.traces.length - 1] ?? null);
      await refresh(null);
      setAnalyticsTick((t) => t + 1);
    } catch (e) {
      pushLog(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function onEvolve() {
    setBusy(true);
    try {
      const result = await evolveRound();
      pushLog(`evolve ${result.status} v${result.version}`);
      if (result.status === "committed" && graph) {
        const next = await fetchGraph(Number(result.version));
        const enforced = next.edges.find((e) => e.enforced);
        if (enforced) setSelectedEdge(enforced);
      }
      await refresh(null);
      setAnalyticsTick((t) => t + 1);
    } catch (e) {
      pushLog(String(e));
    } finally {
      setBusy(false);
    }
  }

  const enforcedEdges = useMemo(
    () => (graph?.edges ?? []).filter((e) => e.enforced),
    [graph],
  );

  return (
    <main style={{ padding: 24, maxWidth: 1280, margin: "0 auto" }}>
      <header style={{ marginBottom: 20 }}>
        <h1 style={{ margin: 0 }}>EvoGraph</h1>
        <p className="muted" style={{ margin: "8px 0 0" }}>
          Procedural memory harness — graph steers, evolves, and enforces guardrails
        </p>
        <div style={{ display: "flex", gap: 8, marginTop: 12, flexWrap: "wrap" }}>
          <button disabled={busy} onClick={onRunDemo}>
            Run demo task ({DEMO_TASK})
          </button>
          <button disabled={busy} onClick={onEvolve}>
            Evolve one round
          </button>
          <button disabled={busy} onClick={() => refresh(null)}>
            Refresh
          </button>
        </div>
      </header>

      <div className="row">
        <div className="col panel">
          <h3 style={{ marginTop: 0 }}>
            Graph {graph ? `v${graph.version}` : ""}
            {enforcedEdges.length > 0 && (
              <span style={{ color: "#f87171", fontSize: 13, marginLeft: 8 }}>
                {enforcedEdges.length} enforced
              </span>
            )}
          </h3>
          {graph ? (
            <GraphView nodes={graph.nodes} edges={graph.edges} highlightNode={highlightNode} />
          ) : (
            <p className="muted">Loading graph…</p>
          )}
        </div>
        <div className="col" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <MetricsPanel
            metrics={metrics}
            versions={versions}
            selectedVersion={selectedVersion}
            onSelectVersion={setSelectedVersion}
          />
          <TracePanel trace={trace} selectedEdge={selectedEdge} />
          <AnalyticsPanel refreshToken={analyticsTick} />
          <div className="panel">
            <h3 style={{ marginTop: 0 }}>Live log</h3>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12, color: "#94a3b8" }}>
              {log.map((l, i) => (
                <li key={i}>{l}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </main>
  );
}
