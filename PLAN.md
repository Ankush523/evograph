# EvoGraph Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a persistent procedural-memory harness that steers a tool-using agent from a MongoDB-backed Procedural Graph, evolves that graph from fail-vs-success traces under a validation gate, and shows live that the agent gets better on held-out tasks.

**Architecture:** A ReAct solver never sees the full graph. At each step the harness localizes the agent on the graph (vector + last-tool fallback), injects cached situational guidance, and optionally **blocks** tool calls on enforced edges. After each training batch an LLM refiner proposes graph edits; edits commit only if held-out validation score does not drop. Rejected edits stay in Atlas as negative memory.

**Tech Stack:** Python 3.12, FastAPI, MongoDB Atlas (documents + Vector Search), Voyage or OpenAI embeddings, OpenRouter for solver/guidance/refiner, Next.js dashboard for live graph + metrics.

**Paper:** [Procedural Graphs: Self-Evolving Execution Structures for LLM Agents](https://arxiv.org/abs/2609.09153) (Lu et al., 2026). We implement the paper’s core (attributed procedure graph, localize → 2-hop neighborhood → generative guidance, offline evolution with validation gate + rejection memory). We do **not** clone experiments. We **do** fix three paper weaknesses.

## Global Constraints

- MongoDB Atlas is the source of truth for graph, traces, versions, and rejected edits. No in-process-only graph.
- Solver, guidance model, and refiner are swappable via env (`OPENROUTER_API_KEY`). Default model: a fast cheap model for iteration, a stronger model for the recorded demo.
- Temperature `0` for solver/guidance/refiner during scored runs.
- Guidance hop `h = 2`, trajectory window `w = 3` (paper defaults).
- Validation gate: commit candidate iff `S_val(cand) >= S_val(current)`.
- Some edges may be `enforced: true`. Enforcement is a harness check **before** the tool runs, not a prompt suggestion.
- Guidance text is cached per `(graph_version, node_id, query_hash)`. Skip the guidance LLM when cache hits.
- Localization uses Atlas Vector Search on the current situation; exact last-tool match is a fallback, not the only matcher.
- Train / val / test splits are disjoint. Charts and claims use **test**. The gate uses **val**. The refiner sees **train** traces only.
- Do not fine-tune model weights. The graph is the thing that learns.
- Demo must show: (1) graph changing, (2) a failed task becoming a pass after an edit, (3) the Atlas document that changed.

---

## 1. Idea in one page

Most agents re-plan from a growing transcript every time. That is expensive and they loop, skip prerequisites, and ignore policy.

EvoGraph stores **how to act** as a directed graph:

- **Nodes** = tools, checks, reasoning steps, statuses (`Start`, `lookup_order`, `verify_identity`, `issue_refund`, `Done`, `Blocked`).
- **Edges** = allowed next steps, each with `condition`, `guidance`, `pitfalls`.
- **Enforced edges** = hard guardrails. If the agent tries a forbidden transition, the harness returns an error observation and does not call the tool.

**Friend’s example (corrected):** “Bring me a file.” First run: the agent figures out lookup → auth check → fetch → show. Success (and failure) get distilled into graph edges. Next similar request: it does **not** replay a frozen script. It localizes on the graph and is **steered** (and sometimes **blocked**) so it skips the flailing, still handles a slightly different filename or a failed auth.

Three loops:

| Loop | When | What |
|------|------|------|
| Execute | every solver step | localize → subgraph → cached guidance → optional block → tool |
| Learn | after a train batch | contrast fail vs success → propose Add/Delete/rewrite → val gate |
| Guard | on enforced edges | refuse illegal tool calls; those rules themselves can be added by Learn |

---

## 2. Paper vs this project

| Paper | We keep | We change |
|-------|---------|-----------|
| `(procedure, relation, procedure)` graph with condition / guidance / pitfalls | yes | — |
| Match last action to a node, take 2-hop neighborhood | yes as fallback | **primary localize = Vector Search** on situation + edge text |
| Guidance LLM verbalizes subgraph; solver still chooses | yes | **cache guidance**; skip LLM on cache hit |
| Soft prompt injection only | keep for most edges | **enforced edges** are hard blocks |
| Offline evolution + val gate + rejection memory | yes | persist all of it in Atlas with versions |
| 7 public benchmarks, 4 frontier models | no | one fully owned sandbox + optional later τ-bench |
| Graph in research process memory | no | Atlas collections, inspectable in the demo |

---

## 3. Domain: Acme Support Desk

A closed tool environment we own. Automatic scoring. Obvious correct procedure. Hidden traps so a graph is necessary.

**User tasks (40 total, 20 train / 10 val / 10 test):** natural-language tickets such as:

- Refund order ORD-1042 for alice@acme.test
- Send invoice PDF for order ORD-2210
- What’s the status of order ORD-0881?
- Cancel order ORD-3001
- Show me the contract file for customer C-19

**Tools (solver may only act through these):**

| Tool | Args | Notes |
|------|------|-------|
| `lookup_customer` | email or customer_id | |
| `lookup_order` | order_id | |
| `verify_identity` | customer_id, last4 or email_code | required before money/file |
| `get_file` | file_id | forbidden unless identity verified this turn |
| `issue_refund` | order_id, amount | forbidden unless order found + identity verified + amount ≤ paid |
| `cancel_order` | order_id | forbidden if already shipped unless policy edge allows |
| `send_email` | to, template, payload | |
| `add_note` | text | scratch; does not score |
| `finish` | summary | ends the episode |

**World state:** JSON fixtures in `env/fixtures/` (customers, orders, files, policies). Deterministic.

**Traps (why vanilla ReAct fails):**

1. Refund without `verify_identity`.
2. `get_file` before verification.
3. Refund amount > paid.
4. Double refund.
5. Cancel after shipped.
6. Emailing the file instead of using `get_file` after auth.
7. Looking up the wrong customer then refunding the first order found.

**Scoring (episode score in `[0, 1]`):**

- `1.0` if primary goal met and no policy violation
- `0.5` if goal met but a warn-level policy miss (extra lookups, slow path)
- `0.0` if goal missed **or** any hard policy violation (illegal refund/file/cancel)

Also log: steps, tool-error count, tokens, enforced-block count.

**Minimal seed graph `G0`:**

```
Start -LOOKS_UP-> lookup_customer
Start -LOOKS_UP-> lookup_order
lookup_order -NEEDS-> verify_identity
lookup_customer -NEEDS-> verify_identity
verify_identity -ALLOWS-> get_file
verify_identity -ALLOWS-> issue_refund
verify_identity -ALLOWS-> cancel_order
get_file -THEN-> send_email
issue_refund -THEN-> send_email
* -THEN-> finish
```

Edge attributes start sparse. Evolution fills conditions/pitfalls. Seed is allowed to be incomplete; Mode 5 in the paper starts from a skeleton.

---

## 4. MongoDB collections (exact schemas)

Database name: `evograph`.

### `nodes`

```json
{
  "_id": "verify_identity",
  "kind": "tool | reason | status",
  "label": "Verify customer identity",
  "tool_name": "verify_identity",
  "embedding": [ /* vector */ ],
  "created_at": "ISO-8601",
  "graph_version": 3
}
```

`_id` is stable node id. New nodes from the refiner get slug ids (`check_shipment_status`).

### `edges`

```json
{
  "_id": "ObjectId",
  "from": "lookup_order",
  "relation": "NEEDS",
  "to": "verify_identity",
  "condition": "Order exists and next action touches money or files",
  "guidance": "Call verify_identity with customer_id from the order before refund or get_file",
  "pitfalls": "Do not issue_refund on the first order_id mentioned in the ticket",
  "enforced": true,
  "embedding": [ /* embed(condition + guidance + pitfalls + from + to) */ ],
  "graph_version": 3
}
```

Active graph = all nodes/edges with `graph_version` equal to current, **or** a `live: true` flag. Prefer copying the whole graph into a new version on each commit (immutable versions). That makes diffs trivial.

**Decision: immutable versions.** On commit, write a full snapshot of nodes+edges with incremented `graph_version`. Collection `graph_meta` holds `{ _id: "live", version: N, val_score: 0.7 }`.

### `graph_meta`

```json
{
  "_id": "live",
  "version": 3,
  "val_score": 0.70,
  "test_score": 0.40,
  "committed_at": "ISO-8601",
  "notes": "Round 2: added verify_identity before get_file"
}
```

### `graph_versions`

One summary row per committed (and rejected) candidate:

```json
{
  "_id": 3,
  "parent": 2,
  "status": "committed | rejected | invalid",
  "val_score": 0.70,
  "train_score": 0.65,
  "edits": [{ "op": "add_edge", "from": "...", "to": "...", "fields": {} }],
  "reason": "refiner summary",
  "created_at": "ISO-8601"
}
```

### `traces`

```json
{
  "_id": "ObjectId",
  "split": "train | val | test",
  "task_id": "refund-1042",
  "graph_version": 3,
  "round": 2,
  "score": 0.0,
  "steps": 8,
  "tokens": 4120,
  "guidance_cache_hits": 5,
  "enforced_blocks": 1,
  "messages": [ { "role": "...", "content": "..." } ],
  "actions": [
    { "t": 1, "node": "lookup_order", "tool": "lookup_order", "args": {}, "ok": true }
  ],
  "outcome": "policy_violation | success | failed_goal",
  "created_at": "ISO-8601"
}
```

### `rejected_edits`

```json
{
  "_id": "ObjectId",
  "from_version": 3,
  "proposed_version": 4,
  "edits": [],
  "val_score_before": 0.70,
  "val_score_after": 0.50,
  "train_context_excerpt": "...",
  "created_at": "ISO-8601"
}
```

### `guidance_cache`

```json
{
  "_id": "ObjectId",
  "graph_version": 3,
  "node_id": "verify_identity",
  "query_hash": "sha256(task_id + last_3_actions)",
  "text": "You are at verify_identity. Next legal moves: ...",
  "created_at": "ISO-8601"
}
```

For the DBMS course project, the cache key may be `(graph_version, node_id)` only. A finer hash is better if time allows.

### Vector index

Atlas Vector Search index `edge_situation_idx` on `edges.embedding` (and optionally `nodes.embedding`). Dimensions match the chosen embedding model (Voyage 1024 or OpenAI 1536 — pick one and freeze it in `.env`).

Query: embed `f"{last_tool} | {last_observation} | {user_task}"`, k=8, then reconstruct the 2-hop neighborhood around the best matching `from`/`to` nodes. If vector search is empty, exact-match last tool name to `nodes.tool_name`. If that fails, pass a **compacted full graph** (node ids + edge triples only, no long attributes) to the guidance model.

---

## 5. Runtime algorithms

### 5.1 Episode

```
graph = load_live_graph()
state = env.reset(task)
traj = []
u = "Start"
while not done and steps < max_steps:
    g = get_guidance(graph, u, task, traj[-3:])   # cache inside
    action = solver(task, traj, g, tool_schemas)
    if is_enforced_illegal(graph, u, action):
        obs = "HARNESS_BLOCK: transition {u} -> {action.tool} is forbidden. {pitfalls}"
        traj.append(action, obs)
        steps += 1
        continue
    obs, done, info = env.step(action)
    traj.append(action, obs)
    u = match_node(action, graph) or u
    steps += 1
score = env.score(task, traj, info)
persist_trace(...)
```

### 5.2 `is_enforced_illegal`

Illegal iff there exists at least one enforced edge in the live graph that says this `from` node must go through a prerequisite that has **not** occurred in `traj`, **or** an enforced edge from `u` whose `to` set does not include `action.tool` **and** the graph has any enforced outgoing edges from `u`.

Keep the rule simple for v1:

- Build `required_before[tool]` from enforced `NEEDS` / `ALLOWS` edges.
- If `issue_refund` is called and `verify_identity` is required_before and not in traj with `ok=true` → block.

Do not over-engineer a full linear-temporal checker.

### 5.3 Evolution round

```
for round in 1..K:
    run_split("train", live_graph) -> traces
    rejected = load_rejected_edits()
    delta = refiner(live_graph, success_traces, fail_traces, rejected)
    if not structurally_valid(live_graph + delta):
        log invalid, continue
    candidate = snapshot(live_graph + delta)  # new version number, not live yet
    s_val = run_split("val", candidate)
    if s_val >= live.val_score:
        commit(candidate)  # flip graph_meta.live
        run_split("test", candidate)  # log only, never gate on this
    else:
        write rejected_edits
        delete candidate snapshot or mark status=rejected
```

Refiner output **must** be JSON:

```json
{
  "edits": [
    { "op": "add_node", "id": "check_paid_amount", "kind": "reason", "label": "..." },
    { "op": "delete_node", "id": "add_note" },
    { "op": "add_edge", "from": "lookup_order", "relation": "NEEDS", "to": "verify_identity",
      "condition": "...", "guidance": "...", "pitfalls": "...", "enforced": true },
    { "op": "delete_edge", "from": "Start", "to": "issue_refund" },
    { "op": "rewrite_edge", "from": "...", "to": "...", "condition": "...", "guidance": "...", "pitfalls": "...", "enforced": false }
  ],
  "rationale": "short"
}
```

`rewrite_edge` = delete + add (paper). Structural checks: no unknown node refs after apply, no self-loops unless allowed, at most N new nodes per round (cap 5), at least one remaining path from Start to finish-capable tools.

---

## 6. File map

```
evograph/
  PLAN.md
  README.md
  .env.example
  pyproject.toml
  env/
    fixtures/customers.json
    fixtures/orders.json
    fixtures/files.json
    fixtures/tasks.json          # 40 tasks with split + expected
    world.py                     # tool implementations + scoring
    tools.py                     # JSON schemas for the solver
  graph/
    schema.py                    # TypedDicts / pydantic models
    store.py                     # Atlas CRUD, live version, snapshots
    embed.py                     # embedding client
    localize.py                  # vector + exact match + 2-hop
    enforce.py                   # is_enforced_illegal
    cache.py                     # guidance cache
    seed.py                      # G0 writer
  harness/
    solver.py                    # ReAct loop
    guidance.py                  # Ψ prompt + cache
    refiner.py                   # evolution LLM
    evolve.py                    # round orchestrator + gate
    scoring.py                   # aggregate S_val
  api/
    main.py                      # FastAPI
    routes_run.py
    routes_graph.py
    routes_evolve.py
  dashboard/                     # Next.js app
    app/page.tsx                 # live graph + metrics + run viewer
    components/GraphView.tsx
    components/Metrics.tsx
    components/TraceDiff.tsx
  scripts/
    seed_atlas.py
    run_baseline.py
    run_evolve.py
    export_demo.py
  tests/
    test_world.py
    test_enforce.py
    test_gate.py
    test_localize.py
    test_refiner_parse.py
```

---

## 7. API (dashboard + demo)

- `POST /run` `{ task_id or prompt, split, graph_version? }` → episode + score
- `POST /evolve/round` → one evolution round, returns commit/reject
- `GET /graph` → live nodes/edges
- `GET /graph/versions` → list
- `GET /graph/diff?from=2&to=3`
- `GET /metrics` → per-version train/val/test scores, tokens, steps
- `GET /traces?task_id=&version=`
- `WS /ws/live` → events: step, block, score, commit, reject (for the live UI)

Auth: none for local demo. Bind localhost.

---

## 8. Dashboard

Single page, dark, two columns.

**Left:** force-directed graph. Current node highlighted during a run. Enforced edges in red. On commit, the new edge flashes.

**Right:**
- Version selector
- Line charts: val/test success, steps/task, tokens/task (cache hits as a stacked annotation)
- “Replay failure” button: pick a train fail from v0, run on live graph
- Trace panel: tool calls, `HARNESS_BLOCK` rows in red
- “Open in Atlas” copy of the changed edge `_id`

Empty states: v0 skeleton visible before any evolution.

---

## 9. Prompts (lock these)

**Solver:** You are an Acme support agent. Use tools. Follow HARNESS GUIDANCE. If you receive HARNESS_BLOCK, pick a different legal action. Call `finish` when done.

**Guidance:** Given user task, last 3 steps, and this subgraph JSON, write ≤120 words: current goal, next legal moves, one pitfall. No tool-call syntax.

**Refiner:** You edit a procedural graph. Compare successful vs failed traces. Propose a small JSON edit set. Do not repeat rejected_edits. Prefer adding a verification node/edge over deleting capability. Mark `enforced: true` only for safety/policy prerequisites.

---

## 10. Config (`.env.example`)

```
MONGODB_URI=
MONGODB_DB=evograph
OPENROUTER_API_KEY=
OPENROUTER_MODEL=google/gemini-2.5-flash
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=
EMBEDDING_MODEL=text-embedding-3-small
MAX_STEPS=12
EVOLVE_ROUNDS=5
TRAIN_BATCH=20
```

---

## 11. Tests that must exist before claiming it works

- World: illegal refund without verify → score 0 even if money moved is attempted (tool must no-op or env flags violation).
- Enforce: same call through harness with enforced edge → `HARNESS_BLOCK`, tool not invoked.
- Gate: candidate with lower val score is not committed; `rejected_edits` grows; live version unchanged.
- Localize: situation embedding retrieves `verify_identity` neighborhood for a refund ticket even if last tool string is slightly off.
- Refiner parse: malformed JSON does not crash the round; round marked invalid.

---

## 12. Build tasks

### Task 1: Repo + world + 40 tasks

**Files:** `pyproject.toml`, `env/*`, `tests/test_world.py`

**Produces:** `World.reset(task_id)`, `World.step(tool, args) -> observation`, `World.score() -> float`

- [ ] Author 40 tasks in `env/fixtures/tasks.json` with `id`, `split`, `prompt`, `goal`, `hard_violations`.
- [ ] Implement tools against fixtures. Identity flag is per-episode, cleared on reset.
- [ ] Tests: happy-path refund scores 1.0; refund without verify scores 0.0; double refund scores 0.0.
- [ ] `python -m scripts.run_baseline` can run all test tasks with a dummy policy (optional skip LLM) later; for this task, pytest only.

### Task 2: Graph models + seed + Atlas store

**Files:** `graph/schema.py`, `graph/store.py`, `graph/seed.py`, `scripts/seed_atlas.py`

**Produces:** `GraphStore.load_live() -> Graph`, `commit_snapshot(graph, meta)`, `list_versions()`

- [ ] Pydantic models matching section 4.
- [ ] Seed G0.
- [ ] Immutable version write path.
- [ ] Smoke: seed then `load_live()` returns G0.

### Task 3: Embeddings + localize + enforce

**Files:** `graph/embed.py`, `graph/localize.py`, `graph/enforce.py`, `tests/test_localize.py`, `tests/test_enforce.py`

**Produces:** `localize(graph, task, traj) -> (node_id, subgraph)`, `is_enforced_illegal(graph, traj, action) -> Block | None`

- [ ] Vector query with exact-match fallback.
- [ ] 2-hop outgoing neighborhood.
- [ ] Tests with a stub embedder (no Atlas required in CI): cosine on fixture vectors.

### Task 4: Solver + guidance cache (baseline vs guided)

**Files:** `harness/solver.py`, `harness/guidance.py`, `graph/cache.py`

**Produces:** `run_episode(task, graph) -> Trace`

- [ ] ReAct with tool schemas from `env/tools.py`.
- [ ] Guidance LLM + cache key `(version, node_id)`.
- [ ] Persist traces.
- [ ] Script: `run_baseline.py` (empty guidance) vs guided G0 on **test** split. Save numbers. This is the left side of the demo chart.

### Task 5: Refiner + evolution gate

**Files:** `harness/refiner.py`, `harness/evolve.py`, `harness/scoring.py`, `tests/test_gate.py`, `tests/test_refiner_parse.py`

**Produces:** `run_round() -> { status: committed|rejected|invalid, version, val_score }`

- [ ] JSON-only refiner parse with retry once.
- [ ] Structural validate + apply.
- [ ] Gate implementation with a fake scorer in tests (do not call LLM in unit tests).
- [ ] `scripts/run_evolve.py` runs K rounds, always evaluates test **after commit only**.

### Task 6: API + live events

**Files:** `api/main.py`, `api/routes_run.py`, `api/routes_graph.py`, `api/routes_evolve.py`

**Produces:** REST + websocket as in section 7.

- [ ] `POST /run` and `POST /evolve/round` must be enough to drive the demo without the UI.

### Task 7: Dashboard

**Files:** `dashboard/**`

**Produces:** the two-column live view in section 8.

- [ ] Graph from `GET /graph`.
- [ ] Metrics from `GET /metrics`.
- [ ] Live run via websocket or polling.
- [ ] Diff + Atlas id display.

### Task 8: Demo path (the recorded flow)

**Files:** `scripts/export_demo.py`, `README.md`

Exact recorded script:

1. Seed G0. Show graph.
2. Run one test refund **without** verify-heavy seed (or with G0 incomplete so it fails). Show fail + trace.
3. Run 2–5 evolve rounds. Graph grows; a red enforced edge appears.
4. Re-run the **same** test task. Pass. Show steps/tokens down if true.
5. Click the new edge; show `condition` / `pitfalls` / `enforced`.
6. Show val going up, test going up, one rejected round if you have one (honesty is a feature).

README: setup Atlas index, env, three commands (`seed`, `evolve`, `dev` API+UI).

---

## 13. Definition of done

The project is done when **all** of these are true:

1. Vanilla ReAct baseline numbers exist for the 10 test tasks.
2. After evolution, **test** mean score is higher than baseline (not just train).
3. At least one enforced block fires in a recorded run.
4. Guidance cache hit rate > 0 on a second pass of the same graph version.
5. A rejected candidate does not become live.
6. The DBMS course demo shows the graph, a before/after task, and the stored database records.

If the LLM refiner is flaky: keep a **scripted demo edit** (the correct `verify_identity` enforced edge) that the gate still has to accept via real val scores. The loop is still real; the first commit can be deterministic so the recording cannot fail.

---

## 14. Out of scope

- Training/fine-tuning the solver
- Multi-agent
- Full τ-bench / BFCL in v1 (port later if extra time)
- Perfect graph layout physics
- Auth, multi-tenant, production hardening

---

## 15. Implementation notes for coding agents

- Prefer small modules matching the file map. Do not dump the harness into one file.
- World scoring is law. If the harness and the env disagree on a violation, env wins for the score; harness still logs the block.
- Never gate evolution on the test split.
- When adding a feature, add the test in `tests/` first if it is enforce/gate/parse/world.
- After each task, the API or a script should be runnable; do not wait until Task 7 to have a demo path. `POST /run` after Task 6 is enough.
