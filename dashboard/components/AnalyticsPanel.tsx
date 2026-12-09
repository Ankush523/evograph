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

  const cols = rows.length > 0 ? Object.keys(rows[0] as object) : [];

  return (
    <section className="panel panel--analytics" aria-labelledby="analytics-heading">
      <div className="panel-header--split">
        <div className="panel-header-main">
          <h2 id="analytics-heading" className="panel-title">
            Analytics
          </h2>
          <p className="panel-subtitle">
            SQLite aggregates — evolution, failures, blocks.
          </p>
        </div>
        {rows.length > 0 && (
          <div className="panel-header-actions">
            <span className="badge badge--version">{rows.length} rows</span>
          </div>
        )}
      </div>
      <label className="field-row field-row--stack">
        Query
        <select
          className="select"
          value={selected}
          onChange={(e) => setSelected(e.target.value)}
        >
          {names.map((n) => (
            <option key={n} value={n}>
              {n}
            </option>
          ))}
        </select>
      </label>
      {error && <div className="alert alert--error alert--compact">{error}</div>}
      {rows.length === 0 && !error ? (
        <p className="empty-state">No rows yet — run tasks to populate executions.</p>
      ) : (
        <div className="table-wrap table-wrap--scroll table-wrap--flush">
          <table className="table table--analytics">
            <thead>
              <tr>
                {cols.map((c) => (
                  <th key={c}>{c}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.slice(0, 30).map((row, i) => (
                <tr key={i}>
                  {cols.map((c) => (
                    <td key={c} className="mono">
                      {String((row as Record<string, unknown>)[c] ?? "")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}