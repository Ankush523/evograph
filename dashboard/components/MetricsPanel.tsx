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

  return (
    <div className="panel">
      <h3 style={{ marginTop: 0 }}>Metrics</h3>
      {live && (
        <p className="muted">
          Live v{live.version} · val {fmt(live.val_score)} · test {fmt(live.test_score)}
        </p>
      )}
      <label className="muted">
        Version{" "}
        <select
          value={selectedVersion ?? ""}
          onChange={(e) => onSelectVersion(Number(e.target.value))}
          style={{
            marginLeft: 8,
            background: "#0b0f14",
            color: "#e6edf3",
            border: "1px solid #1e2a38",
            borderRadius: 6,
            padding: "4px 8px",
          }}
        >
          {versions.map((v) => (
            <option key={v.version} value={v.version}>
              v{v.version} ({v.status}) val={fmt(v.val_score)} test={fmt(v.test_score)}
            </option>
          ))}
        </select>
      </label>
      <table style={{ width: "100%", marginTop: 12, fontSize: 13, borderCollapse: "collapse" }}>
        <thead>
          <tr style={{ textAlign: "left", color: "#8b9cb3" }}>
            <th>Ver</th>
            <th>N</th>
            <th>Score</th>
            <th>Steps</th>
            <th>Tokens</th>
            <th>Blocks</th>
            <th>Cache</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.graph_version} style={{ borderTop: "1px solid #1e2a38" }}>
              <td>v{r.graph_version}</td>
              <td>{r.count}</td>
              <td>{fmt(r.mean_score)}</td>
              <td>{fmt(r.mean_steps)}</td>
              <td>{fmt(r.mean_tokens)}</td>
              <td>{r.enforced_blocks ?? 0}</td>
              <td>{r.guidance_cache_hits ?? 0}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function fmt(n: number | undefined | null): string {
  if (n == null || Number.isNaN(n)) return "—";
  return n.toFixed(2);
}
