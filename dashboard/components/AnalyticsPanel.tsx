"use client";

import { useCallback, useEffect, useState } from "react";
import { fetchAnalytics, listAnalytics } from "@/lib/api";

type Props = {
  refreshToken?: number;
};

export function AnalyticsPanel({ refreshToken = 0 }: Props) {
  const [names, setNames] = useState<string[]>([]);
  const [selected, setSelected] = useState("evolution");
  const [rows, setRows] = useState<Record<string, unknown>[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async (name: string) => {
    try {
      const data = await fetchAnalytics(name);
      setRows(data.rows);
      setError(null);
    } catch (e) {
      setError(String(e));
      setRows([]);
    }
  }, []);

  useEffect(() => {
    listAnalytics()
      .then((q) => {
        setNames(q);
        if (!q.includes(selected) && q.length) setSelected(q[q.length - 1]);
      })
      .catch((e) => setError(String(e)));
  }, [refreshToken, selected]);

  useEffect(() => {
    if (selected) load(selected);
  }, [selected, load, refreshToken]);

  const cols =
    rows.length > 0
      ? Object.keys(rows[0] as object)
      : [];

  return (
    <div className="panel">
      <h3 style={{ marginTop: 0 }}>SQL analytics</h3>
      <select
        value={selected}
        onChange={(e) => setSelected(e.target.value)}
        style={{ marginBottom: 12, width: "100%" }}
      >
        {names.map((n) => (
          <option key={n} value={n}>
            {n}
          </option>
        ))}
      </select>
      {error && <p style={{ color: "#f87171", fontSize: 13 }}>{error}</p>}
      {rows.length === 0 && !error ? (
        <p className="muted">No rows yet — run tasks to populate executions.</p>
      ) : (
        <div style={{ overflowX: "auto", maxHeight: 220 }}>
          <table style={{ width: "100%", fontSize: 12, borderCollapse: "collapse" }}>
            <thead>
              <tr>
                {cols.map((c) => (
                  <th key={c} style={{ textAlign: "left", padding: "4px 6px", color: "#94a3b8" }}>
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.slice(0, 30).map((row, i) => (
                <tr key={i}>
                  {cols.map((c) => (
                    <td key={c} style={{ padding: "4px 6px", borderTop: "1px solid #1e293b" }}>
                      {String((row as Record<string, unknown>)[c] ?? "")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}