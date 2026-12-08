const API = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export type GraphNode = {
  id: string;
  kind: string;
  label: string;
  tool_name?: string | null;
};

export type GraphEdge = {
  id: string;
  from: string;
  to: string;
  relation: string;
  condition?: string;
  guidance?: string;
  pitfalls?: string;
  enforced?: boolean;
};

export type GraphPayload = {
  version: number;
  nodes: GraphNode[];
  edges: GraphEdge[];
};

export type MetricsPayload = {
  by_version: Array<{
    graph_version: number;
    count: number;
    mean_score: number;
    mean_steps?: number;
    mean_tokens?: number;
    enforced_blocks?: number;
    guidance_cache_hits?: number;
  }>;
  live: { version?: number; val_score?: number; test_score?: number } | null;
};

export async function fetchGraph(version?: number): Promise<GraphPayload> {
  const url = version != null ? `${API}/graph?version=${version}` : `${API}/graph`;
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function fetchMetrics(): Promise<MetricsPayload> {
  const r = await fetch(`${API}/metrics`, { cache: "no-store" });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function fetchVersions(): Promise<
  Array<{ version: number; status: string; val_score?: number; test_score?: number }>
> {
  const r = await fetch(`${API}/graph/versions`, { cache: "no-store" });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function runTask(taskId: string): Promise<Record<string, unknown>> {
  const r = await fetch(`${API}/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ task_id: taskId, use_guidance: true }),
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function evolveRound(): Promise<Record<string, unknown>> {
  const r = await fetch(`${API}/evolve/round`, { method: "POST" });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function fetchTraces(taskId: string): Promise<{ traces: Record<string, unknown>[] }> {
  const r = await fetch(`${API}/traces?task_id=${encodeURIComponent(taskId)}`, {
    cache: "no-store",
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export function liveWsUrl(): string {
  const base = API.replace(/^http/, "ws");
  return `${base}/ws/live`;
}

export async function listAnalytics(): Promise<string[]> {
  const r = await fetch(`${API}/analytics`, { cache: "no-store" });
  if (!r.ok) throw new Error(await r.text());
  const body = await r.json();
  return body.queries as string[];
}

export async function fetchAnalytics(
  name: string,
): Promise<{ name: string; rows: Record<string, unknown>[] }> {
  const r = await fetch(`${API}/analytics/${encodeURIComponent(name)}`, {
    cache: "no-store",
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}
