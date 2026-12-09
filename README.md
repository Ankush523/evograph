# EvoGraph

Persistent **procedural memory** for tool-using agents. A SQLite-backed procedural graph steers execution, evolves from fail-vs-success traces under a validation gate, and enforces guardrails before tools run. Combines the EvoGraph harness with relational analytics (graph versions, executions, enforcer decisions, evolution rounds).

Based on [Procedural Graphs (Lu et al., 2026)](https://arxiv.org/abs/2609.09153).

## What it does

| Loop | When | What |
|------|------|------|
| **Execute** | every step | localize on graph → cached guidance → optional **HARNESS_BLOCK** → tool |
| **Learn** | after train batch | refiner proposes graph edits → **val gate** commits or rejects |
| **Guard** | enforced edges | hard blocks illegal tool calls (not just prompt advice) |

The database (`EVOGRAPH_DB`, default `./data/evograph.db`) is the **single source of truth**: immutable `graph_version` snapshots, normalized `execution` / `execution_step` traces, `enforcer_decision`, `evolve_round`, and `rejected_edit` memory.

## Quick start (offline demo)

```bash
cd /path/to/evograph
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

pytest -q

python -m scripts.seed_atlas --reset --reset-history
python -m scripts.run_evolve --offline --rounds 1
python -m scripts.run_baseline --offline
python -m scripts.export_demo
```

## Production (SQLite + OpenRouter)

1. Copy `.env.example` → `.env` and set `EVOGRAPH_DB`, `OPENROUTER_API_KEY`, and optional `OPENAI_API_KEY` for embeddings.

2. Seed G0:

   ```bash
   python -m scripts.seed_atlas --reset
   ```

3. Start API:

   ```bash
   export $(grep -v '^#' .env | xargs)
   unset EVOGRAPH_OFFLINE EVOGRAPH_MEMORY_DB
   python -m api.main
   ```

4. Dashboard:

   ```bash
   cd dashboard && npm install && npm run dev
   ```

## API

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/run` | Run one task episode (persists to `execution`) |
| `POST` | `/evolve/round` | One evolution round (`evolve_round` row) |
| `GET` | `/graph` | Live or `?version=N` graph |
| `GET` | `/graph/versions` | Version history |
| `GET` | `/graph/diff?from=0&to=1` | Graph diff |
| `GET` | `/metrics` | Aggregated scores by version |
| `GET` | `/traces?task_id=&version=` | Episode traces |
| `GET` | `/analytics` | List SQL analytics query names |
| `GET` | `/analytics/{name}` | Run aggregate query (`path-length`, `procedures`, `transitions`, `failures`, `task-types`, `blocks`, `evolution`) |
| `WS` | `/ws/live` | step / block / score / commit events |

Offline: `EVOGRAPH_OFFLINE=true` and `EVOGRAPH_MEMORY_DB=true` use `RuleBasedModel` and a temp SQLite file when no `EVOGRAPH_DB` is set.

## Schema

See `database/schema.sql` (teammates' relational foundation extended for the live harness) and `database/analytics.sql`.

## Project layout

```
database/     schema.sql, analytics.sql
env/          Acme Support Desk world + 40 tasks
graph/        Schema, SQLite store, localize, enforce, cache
harness/      Solver, guidance, refiner, evolution
api/          FastAPI + analytics + WebSocket
dashboard/    Next.js — GraphView, Metrics, Trace, Analytics
scripts/      seed, baseline, evolve, export_demo
tests/        pytest (API, store, gate, persistence)
```

See `PLAN.md` for the original MongoDB-era spec (historical); runtime persistence is SQLite-only.

**Live classroom demo:** `DEMO_CLASSROOM.md` and `python -m scripts.run_classroom_demo`.