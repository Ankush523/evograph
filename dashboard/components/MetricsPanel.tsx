"use client";

import type { MetricsPayload } from "@/lib/api";

type Props = {
  metrics: MetricsPayload | null;
  versions: Array<{ version: number; status: string; val_score?: number; test_score?: number }>;
  selectedVersion: number | null;
  onSelectVersion: (v: number) => void;
};

export function MetricsPanel({
  metrics,
  versions,
  selectedVersion,
  onSelectVersion,
}: Props) {
  const rows = metrics?.by_version ?? [];
  const live = metrics?.live;
  const selectedRow = rows.find((r) => r.graph_version === selectedVersion);

  return (
    <section className="panel panel--metrics" aria-labelledby="metrics-heading">
      <div className="panel-header--split">
        <div className="panel-header-main">
          <h2 id="metrics-heading" className="panel-title">
            Metrics
          </h2>
          <p className="panel-subtitle">
            Runs and scores per graph version.
          </p>
        </div>
        {live && (
          <div className="panel-header-actions">
            <span className="badge badge--version">Live v{live.version}</span>
          </div>
        )}
      </div>

      {live && (
        <div className="metrics-kpis" aria-label="Live snapshot">
          <div className="kpi-card">
            <span className="kpi-card__label">Validation</span>
            <strong className="kpi-card__value">{fmt(live.val_score)}</strong>
          </div>
          <div className="kpi-card">
            <span className="kpi-card__label">Test</span>
            <strong className="kpi-card__value">{fmt(live.test_score)}</strong>
          </div>
          <div className="kpi-card">
            <span className="kpi-card__label">Runs (selected)</span>
            <strong className="kpi-card__value">{selectedRow?.count ?? 0}</strong>
          </div>
          <div className="kpi-card">
            <span className="kpi-card__label">Mean score</span>
            <strong className="kpi-card__value">{fmt(selectedRow?.mean_score)}</strong>
          </div>
        </div>
      )}

      <label className="field-row field-row--stack">
        Graph snapshot
        <select
          className="select"
          value={selectedVersion ?? ""}
          onChange={(e) => onSelectVersion(Number(e.target.value))}
        >
          {versions.map((v) => (
            <option key={v.version} value={v.version}>
              v{v.version} · {v.status} · val {fmt(v.val_score)} · test {fmt(v.test_score)}
            </option>
          ))}
        </select>
      </label>

      <div className="table-wrap table-wrap--flush">
        <table className="table table--metrics">
          <thead>
            <tr>
              <th>Ver</th>
              <th>Runs</th>
              <th>Score</th>
              <th>Steps</th>
              <th>Blk</th>
              <th>Cache</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={6} className="table-empty">
                  No executions yet — run a task to record metrics.
                </td>
              </tr>
            ) : (
              rows.map((r) => (
                <tr
                  key={r.graph_version}
                  className={selectedVersion === r.graph_version ? "row-active" : undefined}
                >
                  <td>
                    <strong>v{r.graph_version}</strong>
                  </td>
                  <td>{r.count}</td>
                  <td className="mono">{fmt(r.mean_score)}</td>
                  <td className="mono">{fmt(r.mean_steps)}</td>
                  <td>{r.enforced_blocks ?? 0}</td>
                  <td>{r.guidance_cache_hits ?? 0}</td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function fmt(n: number | undefined | null): string {
  if (n == null || Number.isNaN(n)) return "—";
  return n.toFixed(2);
}