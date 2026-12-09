"use client";

import type { TraceAction } from "@/hooks/useRunPlayback";

type Props = {
  trace: Record<string, unknown> | null;
  selectedEdge: Record<string, unknown> | null;
  steps: TraceAction[];
  displayIndex: number;
  playing: boolean;
  onPlay: () => void;
  onPause: () => void;
  onReplay: () => void;
};

function stepStatus(blocked: boolean, ok: boolean | undefined) {
  if (blocked) return { label: "Blocked", className: "step-status step-status--block" };
  if (ok) return { label: "OK", className: "step-status step-status--ok" };
  return { label: "Fail", className: "step-status step-status--fail" };
}

export function TracePanel({
  trace,
  selectedEdge,
  steps,
  displayIndex,
  playing,
  onPlay,
  onPause,
  onReplay,
}: Props) {
  const score = trace?.score != null ? Number(trace.score) : null;
  const passed = score != null && score > 0;
  const blockCount = trace != null ? Number(trace.enforced_blocks ?? 0) : 0;
  const hasPlayback = steps.length > 0 || trace != null;
  const visible = displayIndex < 0 ? [] : steps.slice(0, displayIndex + 1);

  return (
    <section className="panel panel--trace" aria-labelledby="trace-heading">
      <div className="panel-header--split">
        <div className="panel-header-main">
          <h2 id="trace-heading" className="panel-title">
            Trace
          </h2>
          <p className="panel-subtitle">
            Step playback — blocked steps are guardrails, not task failure.
          </p>
        </div>
        {hasPlayback && (
          <div className="panel-header-actions trace-playback-controls">
            {playing ? (
              <button type="button" className="btn btn--sm btn--ghost" onClick={onPause}>
                Pause
              </button>
            ) : (
              <button type="button" className="btn btn--sm btn--ghost" onClick={onPlay}>
                Play
              </button>
            )}
            <button type="button" className="btn btn--sm btn--ghost" onClick={onReplay}>
              Replay
            </button>
          </div>
        )}
      </div>

      {!trace && steps.length === 0 ? (
        <p className="empty-state">Click a task to run and watch step-by-step playback.</p>
      ) : (
        <>
          <div className="trace-score">
            <div className="stat-pill stat-pill--metric">
              <span>Task</span>
              <strong className="mono stat-pill__value--truncate">
                {trace ? String(trace.task_id) : "…"}
              </strong>
            </div>
            <div
              className={`stat-pill stat-pill--metric ${passed ? "stat-pill--ok" : score != null ? "stat-pill--fail" : ""}`}
            >
              <span>Score</span>
              <strong>{score != null ? String(trace?.score) : "…"}</strong>
            </div>
            <div className="stat-pill stat-pill--metric">
              <span>Blocks</span>
              <strong>{trace ? String(trace.enforced_blocks ?? 0) : "…"}</strong>
            </div>
            <div className="stat-pill stat-pill--metric">
              <span>Step</span>
              <strong>
                {displayIndex < 0
                  ? "Start"
                  : `${displayIndex + 1}${steps.length ? ` / ${steps.length}` : ""}`}
              </strong>
            </div>
          </div>

          {passed && blockCount > 0 && (
            <p className="trace-callout">
              Task passed. An early protected-tool attempt was blocked; verify ran, then the refund
              succeeded.
            </p>
          )}

          <ul className="trace-steps">
            {displayIndex < 0 && (
              <li className="trace-step trace-step--current">
                <span className="step-index">·</span>
                <div className="trace-step__body">
                  <span className="mono trace-step-tool">Start</span>
                  <span className="step-status step-status--idle">{playing ? "Playing" : "Ready"}</span>
                </div>
              </li>
            )}
            {visible.map((a, i) => {
              const blocked = String(a.observation || "").includes("HARNESS_BLOCK");
              const current = i === displayIndex;
              const status = stepStatus(blocked, a.ok);
              return (
                <li
                  key={`${a.t ?? i}-${a.tool}`}
                  className={`trace-step${blocked ? " trace-step--block" : ""}${current ? " trace-step--current" : ""}`}
                >
                  <span className="step-index">#{String(a.t ?? i + 1)}</span>
                  <div className="trace-step__body">
                    <span className="mono trace-step-tool">{String(a.tool)}</span>
                    <span className={status.className}>{status.label}</span>
                  </div>
                </li>
              );
            })}
          </ul>
        </>
      )}

      {selectedEdge && (
        <div className="trace-edge-detail">
          <h3 className="panel-title panel-title--sub">
            Enforced edge (evolved guardrail)
          </h3>
          <pre className="pre-json">{JSON.stringify(selectedEdge, null, 2)}</pre>
        </div>
      )}
    </section>
  );
}