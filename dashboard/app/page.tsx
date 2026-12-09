"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { GraphView } from "@/components/GraphView";
import { AnalyticsPanel } from "@/components/AnalyticsPanel";
import { MetricsPanel } from "@/components/MetricsPanel";
import { TaskList } from "@/components/TaskList";
import { TracePanel } from "@/components/TracePanel";
import { BackendBanner } from "@/components/BackendBanner";
import { ThemeToggle } from "@/components/ThemeToggle";
import { useBackendHealth } from "@/hooks/useBackendHealth";
import { useRunPlayback } from "@/hooks/useRunPlayback";
import {
  checkBackendHealth,
  evolveRound,
  fetchGraph,
  fetchMetrics,
  fetchTasks,
  fetchTraces,
  fetchVersions,
  liveWsUrl,
  runTaskStream,
  type GraphEdge,
  type GraphPayload,
  type MetricsPayload,
  type TaskRow,
} from "@/lib/api";

const FALLBACK_DEMO_TASK = "classroom-show-refund-1";

export default function HomePage() {
  const [graph, setGraph] = useState<GraphPayload | null>(null);
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [versions, setVersions] = useState<
    Array<{ version: number; status: string; val_score?: number; test_score?: number }>
  >([]);
  const [selectedVersion, setSelectedVersion] = useState<number | null>(null);
  const [trace, setTrace] = useState<Record<string, unknown> | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<GraphEdge | null>(null);
  const [busy, setBusy] = useState(false);
  const [analyticsTick, setAnalyticsTick] = useState(0);
  const [tasks, setTasks] = useState<TaskRow[]>([]);
  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [wsLive, setWsLive] = useState(false);
  const { online: backendOnline, lastError: backendError, checking: backendChecking, retryNow } =
    useBackendHealth();

  const playback = useRunPlayback();
  const playbackRef = useRef(playback);
  playbackRef.current = playback;

  const demoTaskId =
    selectedTaskId ??
    tasks.find((t) => t.id === FALLBACK_DEMO_TASK)?.id ??
    tasks.find((t) => t.split === "test")?.id ??
    tasks[0]?.id ??
    FALLBACK_DEMO_TASK;

  const refresh = useCallback(async (graphVersionOverride?: number) => {
    const graphVersion =
      graphVersionOverride !== undefined
        ? graphVersionOverride
        : selectedVersion ?? undefined;
    if (!(await checkBackendHealth())) {
      setLoadError("API unreachable at /api/health (is FastAPI running on port 8000?)");
      return false;
    }
    try {
      const [g, m, vers] = await Promise.all([
        fetchGraph(graphVersion),
        fetchMetrics(),
        fetchVersions(),
      ]);
      setGraph(g);
      setMetrics(m);
      setVersions(vers);
      setLoadError(null);
      fetchTasks()
        .then((rows) => {
          setTasks(rows);
          setSelectedTaskId((prev) => {
            if (prev) return prev;
            const preferred = rows.find((t) => t.id === FALLBACK_DEMO_TASK);
            return preferred?.id ?? rows[0]?.id ?? null;
          });
        })
        .catch(() => undefined);
      if (selectedVersion == null && g.version != null) setSelectedVersion(g.version);
      return true;
    } catch (e) {
      const msg = String(e);
      setLoadError(msg);
      return false;
    }
  }, [selectedVersion]);

  useEffect(() => {
    refresh().catch((e) => setLoadError(String(e)));
  }, [refresh]);

  useEffect(() => {
    if (backendOnline) {
      setLoadError((prev) =>
        prev?.includes("API unreachable") || prev?.includes("/api/health") ? null : prev,
      );
    }
  }, [backendOnline]);

  useEffect(() => {
    if (selectedVersion == null) return;
    fetchGraph(selectedVersion)
      .then(setGraph)
      .catch(() => undefined);
  }, [selectedVersion]);

  useEffect(() => {
    const ws = new WebSocket(liveWsUrl());
    ws.onopen = () => setWsLive(true);
    ws.onclose = () => setWsLive(false);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data) as Record<string, unknown>;
        if (msg.type === "score" && !playbackRef.current.isRunActive()) {
          refresh().catch(() => undefined);
        }
        if (msg.type === "committed") {
          const v = msg.version != null ? Number(msg.version) : null;
          if (v != null && !Number.isNaN(v)) {
            setSelectedVersion(v);
            refresh(v).catch(() => undefined);
          } else {
            refresh().catch(() => undefined);
          }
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

  async function runTaskById(taskId: string) {
    if (busy || playback.playing) return;
    setBusy(true);
    setSelectedTaskId(taskId);
    setTrace(null);
    playback.beginRun();
    try {
      const result = await runTaskStream(taskId, (ev) => {
        if (ev.type === "complete" || ev.type === "error") return;
        playbackRef.current.ingestLiveEvent(ev);
      });
      const tr = await fetchTraces(taskId);
      const doc = tr.traces[tr.traces.length - 1] ?? null;
      setTrace(doc);
      playback.applyTrace(doc);
      await refresh();
      setAnalyticsTick((t) => t + 1);
    } catch (e) {
      setLoadError(String(e));
      playback.pause();
    } finally {
      setBusy(false);
    }
  }

  async function onEvolve() {
    setBusy(true);
    try {
      const result = await evolveRound();
      const version =
        result.version != null ? Number(result.version) : undefined;
      if (result.status === "committed" && version != null) {
        setSelectedVersion(version);
        const next = await fetchGraph(version);
        setGraph(next);
        const enforced = next.edges.find((e) => e.enforced);
        if (enforced) setSelectedEdge(enforced);
        await refresh(version);
      } else {
        await refresh();
      }
      setAnalyticsTick((t) => t + 1);
    } catch (e) {
      setLoadError(String(e));
    } finally {
      setBusy(false);
    }
  }

  const enforcedEdges = useMemo(
    () => (graph?.edges ?? []).filter((e) => e.enforced),
    [graph],
  );

  const liveVersion = metrics?.live?.version ?? graph?.version;
  const graphHighlight = playback.highlightNode;

  const actionsDisabled = busy || playback.playing || !backendOnline;

  return (
    <>
      <BackendBanner
        online={backendOnline}
        checking={backendChecking}
        message={backendError ?? loadError}
        onRetry={() => {
          retryNow().then((ok) => {
            if (ok) refresh();
          });
        }}
      />
      <header className="site-header" role="banner">
        <div className="page-container site-header__inner">
          <div className="brand">
            <svg
              className="brand-mark"
              viewBox="0 0 32 32"
              aria-hidden
              focusable="false"
            >
              <path
                d="M8 23.5 L16 8.5 L25 18.5 M16 8.5 L22.5 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
              />
              <circle cx="8" cy="23.5" r="3.4" />
              <circle cx="16" cy="8.5" r="3.4" />
              <circle cx="25" cy="18.5" r="3.4" />
              <circle cx="22.5" cy="24" r="2.5" />
            </svg>
            <div>
              <h1>EvoGraph</h1>
              <p className="brand-tagline">Live procedural graph harness</p>
            </div>
          </div>
          <div className="header-badges">
            <ThemeToggle />
            {liveVersion != null && (
              <span className="badge badge--version badge--compact">Graph v{liveVersion}</span>
            )}
            {enforcedEdges.length > 0 && (
              <span className="badge badge--enforced badge--compact">{enforcedEdges.length} enforced</span>
            )}
            <span className={`badge badge--compact${wsLive ? " badge--live" : ""}`}>
              {wsLive && <span className="badge-dot" aria-hidden />}
              {wsLive ? "Live WS" : "WS connecting…"}
            </span>
          </div>
        </div>
      </header>

      <div className="demo-bar" role="toolbar" aria-label="Demo actions">
        <div className="page-container demo-bar__inner">
          <div className="demo-bar__card">
            <span className="demo-bar-label">Classroom demo</span>
            <div className="demo-bar-actions">
              <button
                type="button"
                className="btn btn--primary btn--compact"
                disabled={actionsDisabled || !demoTaskId}
                onClick={() => runTaskById(demoTaskId)}
              >
                Run task
              </button>
              <button
                type="button"
                className="btn btn--success btn--compact"
                disabled={actionsDisabled}
                onClick={onEvolve}
              >
                Evolve once
              </button>
              <button
                type="button"
                className="btn btn--ghost btn--compact"
                disabled={busy}
                onClick={() => {
                  fetchMetrics()
                    .then((m) => {
                      const liveV = m.live?.version;
                      if (liveV != null) setSelectedVersion(liveV);
                      return refresh(liveV);
                    })
                    .catch(() => undefined);
                }}
              >
                Refresh
              </button>
            </div>
            <p className="demo-bar-hint">
              <span className="demo-bar-hint__label">Active task</span>
              <strong className="mono">{demoTaskId}</strong>
              <span className="demo-bar-hint__status">
                {busy
                  ? "Running on server…"
                  : playback.playing
                    ? "Playback in progress…"
                    : "Select a test task below."}
              </span>
            </p>
          </div>
        </div>
      </div>

      <main className="main-content page-container">
        {loadError && (
          <div className="alert alert--error" role="alert">
            Could not reach API: {loadError}
          </div>
        )}

        <div className="layout-grid">
          <div className="layout-main">
          <section className="panel panel--hero" aria-labelledby="graph-heading">
            <div className="panel-header">
              <div>
                <h2 id="graph-heading" className="panel-title">
                  Procedural graph
                </h2>
                <p className="panel-subtitle">
                  v{graph?.version ?? "…"} · green enforced · red dashed unguarded · playback highlight
                </p>
              </div>
            </div>
            {graph && graph.nodes.length > 0 ? (
              <GraphView
                nodes={graph.nodes}
                edges={graph.edges}
                highlightNode={graphHighlight}
              />
            ) : loadError ? (
              <p className="muted">Graph unavailable until the API is reachable.</p>
            ) : (
              <p className="muted">Loading graph…</p>
            )}
          </section>
          </div>

          <aside className="sidebar-stack">
            <TaskList
              tasks={tasks}
              selectedTaskId={selectedTaskId}
              onSelect={setSelectedTaskId}
              onRun={runTaskById}
              busy={actionsDisabled}
            />
            <TracePanel
              trace={trace ?? playback.traceMeta}
              selectedEdge={selectedEdge}
              steps={playback.steps}
              displayIndex={playback.displayIndex}
              playing={playback.playing}
              onPlay={playback.play}
              onPause={playback.pause}
              onReplay={playback.replay}
            />
            <MetricsPanel
              metrics={metrics}
              versions={versions}
              selectedVersion={selectedVersion}
              onSelectVersion={setSelectedVersion}
            />
            <AnalyticsPanel refreshToken={analyticsTick} />
          </aside>
        </div>
      </main>
    </>
  );
}