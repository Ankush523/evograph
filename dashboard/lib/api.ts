/**
 * Browser always uses same-origin `/api/*` (Next rewrites → FastAPI).
 * `NEXT_PUBLIC_API_URL` is for server-side / non-proxied deployments only;
 * root `.env` often sets it for docs, but sourcing that into `next dev` breaks
 * the proxy when the page origin is localhost vs 127.0.0.1 or a LAN host.
 */
function apiBase(): string {
  if (typeof window !== "undefined") {
    return `${window.location.origin}/api`;
  }
  const direct = process.env.NEXT_PUBLIC_API_URL;
  return direct ? direct.replace(/\/$/, "") : "http://127.0.0.1:8000";
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** GET /health via the Next.js `/api` proxy (or direct backend). */
export async function checkBackendHealth(): Promise<boolean> {
  try {
    const r = await fetch(`${apiBase()}/health`, { cache: "no-store" });
    if (!r.ok) return false;
    const body = (await r.json()) as { status?: string };
    return body.status === "ok";
  } catch {
    return false;
  }
}

export async function probeBackendWithRetry(
  attempts = 5,
  delayMs = 400,
): Promise<boolean> {
  for (let i = 0; i < attempts; i++) {
    if (await checkBackendHealth()) return true;
    if (i < attempts - 1) await sleep(delayMs);
  }
  return false;
}

async function fetchWithRetry(
  url: string,
  init?: RequestInit,
  attempts = 3,
): Promise<Response> {
  let lastErr: unknown;
  for (let i = 0; i < attempts; i++) {
    try {
      const r = await fetch(url, { ...init, cache: "no-store" });
      if (r.ok || r.status < 500) return r;
      lastErr = new Error(await r.text());
    } catch (e) {
      lastErr = e;
    }
    if (i < attempts - 1) await sleep(300 * (i + 1));
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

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

export type TaskRow = {
  id: string;
  split: string;
  prompt: string;
  task_type?: string;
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

function normalizeEdge(raw: Record<string, unknown>): GraphEdge {
  return {
    id: String(raw.id),
    from: String(raw.from ?? raw.from_id),
    to: String(raw.to ?? raw.to_id),
    relation: String(raw.relation),
    condition: raw.condition as string | undefined,
    guidance: raw.guidance as string | undefined,
    pitfalls: raw.pitfalls as string | undefined,
    enforced: Boolean(raw.enforced),
  };
}

function normalizeGraph(body: GraphPayload): GraphPayload {
  return {
    ...body,
    edges: body.edges.map((e) =>
      normalizeEdge(e as unknown as Record<string, unknown>),
    ),
  };
}

export async function fetchGraph(version?: number): Promise<GraphPayload> {
  const base = apiBase();
  const url = version != null ? `${base}/graph?version=${version}` : `${base}/graph`;
  const r = await fetchWithRetry(url);
  if (!r.ok) throw new Error(await r.text());
  return normalizeGraph(await r.json());
}

export async function fetchMetrics(): Promise<MetricsPayload> {
  const r = await fetchWithRetry(`${apiBase()}/metrics`);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function fetchVersions(): Promise<
  Array<{ version: number; status: string; val_score?: number; test_score?: number }>
> {
  const r = await fetchWithRetry(`${apiBase()}/graph/versions`);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function fetchTasks(split?: string): Promise<TaskRow[]> {
  const q = split ? `?split=${encodeURIComponent(split)}` : "";
  const r = await fetchWithRetry(`${apiBase()}/tasks${q}`);
  if (!r.ok) throw new Error(await r.text());
  const body = await r.json();
  return body.tasks as TaskRow[];
}

export type RunStreamEvent = Record<string, unknown> & { type: string };

export async function runTask(taskId: string): Promise<Record<string, unknown>> {
  const r = await fetch(`${apiBase()}/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ task_id: taskId, use_guidance: true }),
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

async function runTaskReplayFromTrace(
  taskId: string,
  onEvent: (event: RunStreamEvent) => void,
  result: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const tr = await fetchTraces(taskId);
  const doc = tr.traces[tr.traces.length - 1] as Record<string, unknown> | undefined;
  const actions = (doc?.actions as Array<Record<string, unknown>>) ?? [];
  for (const a of actions) {
    const obs = String(a.observation ?? "");
    const blocked = obs.includes("HARNESS_BLOCK");
    onEvent({
      type: blocked ? "block" : "step",
      t: a.t,
      tool: a.tool,
      node: a.node ?? null,
      ok: a.ok,
      observation: obs,
    });
  }
  onEvent({
    type: "score",
    task_id: taskId,
    score: result.score,
    outcome: result.outcome,
    enforced_blocks: result.enforced_blocks,
    steps: result.steps,
  });
  return result;
}

/** Incremental run: NDJSON lines (`step`, `block`, `score`, `complete`, `error`). */
export async function runTaskStream(
  taskId: string,
  onEvent: (event: RunStreamEvent) => void,
): Promise<Record<string, unknown>> {
  const r = await fetch(`${apiBase()}/run/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ task_id: taskId, use_guidance: true }),
  });
  if (r.status === 404) {
    const result = await runTask(taskId);
    return runTaskReplayFromTrace(taskId, onEvent, result);
  }
  if (!r.ok) throw new Error(await r.text());
  const reader = r.body?.getReader();
  if (!reader) throw new Error("run/stream: no response body");

  const decoder = new TextDecoder();
  let buf = "";
  let lastRun: Record<string, unknown> | null = null;

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop() ?? "";
    for (const line of lines) {
      if (!line.trim()) continue;
      const msg = JSON.parse(line) as RunStreamEvent;
      if (msg.type === "error") {
        throw new Error(String(msg.detail ?? "run failed"));
      }
      if (msg.type === "complete") {
        lastRun = (msg.run as Record<string, unknown>) ?? null;
      }
      onEvent(msg);
    }
  }

  if (!lastRun) throw new Error("run/stream: missing complete event");
  return lastRun;
}

export async function evolveRound(): Promise<Record<string, unknown>> {
  const r = await fetch(`${apiBase()}/evolve/round`, { method: "POST" });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function fetchTraces(taskId: string): Promise<{ traces: Record<string, unknown>[] }> {
  const r = await fetch(`${apiBase()}/traces?task_id=${encodeURIComponent(taskId)}`, {
    cache: "no-store",
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export function liveWsUrl(): string {
  if (typeof window !== "undefined") {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const host = window.location.hostname;
    return `${proto}//${host}:8000/ws/live`;
  }
  const direct = process.env.NEXT_PUBLIC_API_URL;
  if (direct) {
    return direct.replace(/^http/, "ws").replace(/\/$/, "") + "/ws/live";
  }
  return "ws://127.0.0.1:8000/ws/live";
}

export async function listAnalytics(): Promise<string[]> {
  const r = await fetch(`${apiBase()}/analytics`, { cache: "no-store" });
  if (!r.ok) throw new Error(await r.text());
  const body = await r.json();
  return body.queries as string[];
}

export async function fetchAnalytics(
  name: string,
): Promise<{ name: string; rows: Record<string, unknown>[] }> {
  const r = await fetch(`${apiBase()}/analytics/${encodeURIComponent(name)}`, {
    cache: "no-store",
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}