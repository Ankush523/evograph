"use client";

type Props = {
  trace: Record<string, unknown> | null;
  selectedEdge: Record<string, unknown> | null;
};

export function TracePanel({ trace, selectedEdge }: Props) {
  const actions = (trace?.actions as Array<Record<string, unknown>>) || [];

  return (
    <div className="panel">
      <h3 style={{ marginTop: 0 }}>Trace &amp; Atlas edge</h3>
      {trace ? (
        <p className="muted">
          {String(trace.task_id)} · score {String(trace.score)} · blocks {String(trace.enforced_blocks ?? 0)}
        </p>
      ) : (
        <p className="muted">Run a task to see the trace.</p>
      )}
      <ul style={{ listStyle: "none", padding: 0, margin: 0, fontSize: 13 }}>
        {actions.map((a, i) => {
          const blocked = String(a.observation || "").includes("HARNESS_BLOCK");
          return (
            <li
              key={i}
              style={{
                padding: "6px 0",
                borderTop: "1px solid #1e2a38",
                color: blocked ? "#f87171" : "#e6edf3",
              }}
            >
              t{String(a.t)}: {String(a.tool)} {a.ok ? "✓" : "✗"}
            </li>
          );
        })}
      </ul>
      {selectedEdge && (
        <div style={{ marginTop: 16, fontSize: 13 }}>
          <strong>Selected edge</strong>
          <pre
            style={{
              background: "#0b0f14",
              padding: 12,
              borderRadius: 8,
              overflow: "auto",
              fontSize: 12,
            }}
          >
            {JSON.stringify(selectedEdge, null, 2)}
          </pre>
          <p className="muted">Copy edge id into Atlas to inspect the live document.</p>
        </div>
      )}
    </div>
  );
}
