# EvoGraph

Persistent **procedural memory** for tool-using agents. A SQLite-backed procedural graph steers execution, evolves from fail-vs-success traces under a validation gate, and enforces guardrails before tools run. Combines the EvoGraph harness with relational analytics (graph versions, executions, enforcer decisions, evolution rounds).

Based on [Procedural Graphs (Lu et al., 2026)](https://arxiv.org/abs/2609.09153).

## What it does

| Loop | When | What |
|------|------|------|
| **Execute** | every step | localize on graph → cached guidance → optional **HARNESS_BLOCK** → tool |
| **Learn** | after train batch | refiner proposes graph edits → **val gate** commits or rejects |
| **Guard** | enforced edges | hard blocks illegal tool calls (not just prompt advice) |

The database (`EVOGRAPH_DB`) is the **single source of truth**: immutable `graph_version` snapshots, normalized `execution` / `execution_step` traces, `enforcer_decision`, `evolve_round`, and `rejected_edit` memory. The classroom demo uses `./data/classroom_demo.db`. The full 40-task atlas uses `./data/evograph.db`.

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

## Classroom demo (recommended)

Python 3.12 or newer. From the repo root, create the virtualenv and install the dashboard once:

```bash
cd /path/to/evograph
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
cd dashboard && npm install && cd ..
```

The classroom launcher defaults to offline mode, including when `.env` is absent; no API keys are needed. Optionally copy `.env.example` to `.env` for local configuration. Leave `NEXT_PUBLIC_API_URL` unset so the browser talks to the Next.js `/api` proxy on port 3000 instead of calling port 8000 directly.

Start both servers with the watchdog. It binds the API on **8000** and the dashboard on **3000**, kills anything already listening on those ports, and relaunches whichever process drops:

```bash
bash scripts/dev_stack.sh
```

The script forces the classroom database and task fixture after it sources `.env`:

- `EVOGRAPH_DB=./data/classroom_demo.db`
- `EVOGRAPH_TASKS_FIXTURE=env/fixtures/classroom_demo_tasks.json`

It defaults `EVOGRAPH_OFFLINE` to `true`. To explicitly use online mode, provide `OPENROUTER_API_KEY` in your environment or `.env` and run `EVOGRAPH_OFFLINE=false bash scripts/dev_stack.sh`. An explicit shell setting takes precedence over `.env` for this flag.

Open `http://127.0.0.1:3000`. Health check: `http://127.0.0.1:8000/health` (the `db` field should be `classroom_demo.db`).

Reset the live graph to version 0 before narrating, then follow `DEMO_CLASSROOM.md`:

```bash
source .venv/bin/activate
export EVOGRAPH_DB=./data/classroom_demo.db
export EVOGRAPH_TASKS_FIXTURE=env/fixtures/classroom_demo_tasks.json
python -m scripts.run_classroom_demo --reset-only
```

The same module without `--reset-only` rehearses the full arc (ten tasks, two evolve rounds) offline. To regenerate the manifest using a fresh temporary database:

```bash
demo_tmp=$(mktemp -d)
python -m scripts.run_classroom_demo --db-path "$demo_tmp/classroom.db" --json-out classroom_demo_manifest.json
```

## Production (SQLite + OpenRouter)

1. Copy `.env.example` → `.env`. For the full atlas, set `EVOGRAPH_DB=./data/evograph.db` and unset `EVOGRAPH_TASKS_FIXTURE`. Set `OPENROUTER_API_KEY`, and optional `OPENAI_API_KEY` for embeddings. Leave `NEXT_PUBLIC_API_URL` unset for local dashboard use.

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

4. Dashboard (port 3000; API stays on port 8000). Prefer `bash scripts/dev_stack.sh` when you want the classroom database and the watchdog. To start Next.js alone:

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
scripts/      seed, baseline, evolve, classroom demo, dev_stack watchdog
tests/        pytest (API, store, gate, persistence)
```

See `PLAN.md` for the original design notes; runtime persistence is SQLite-only.

**Live classroom demo:** `DEMO_CLASSROOM.md`. Start servers with `bash scripts/dev_stack.sh`. Reset or rehearse with `python -m scripts.run_classroom_demo`.