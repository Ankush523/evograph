# EvoGraph

Persistent **procedural memory** for tool-using agents. A MongoDB-backed Procedural Graph steers execution, evolves from fail-vs-success traces under a validation gate, and enforces guardrails before tools run.

Based on [Procedural Graphs (Lu et al., 2026)](https://arxiv.org/abs/2609.09153), adapted for the MongoDB Harness Engineering hackathon.

## What it does

| Loop | When | What |
|------|------|------|
| **Execute** | every step | localize on graph → cached guidance → optional **HARNESS_BLOCK** → tool |
| **Learn** | after train batch | refiner proposes graph edits → **val gate** commits or rejects |
| **Guard** | enforced edges | hard blocks illegal tool calls (not just prompt advice) |

## Quick start (offline demo, no Atlas)

```bash
cd /path/to/evograph
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Run tests
pytest -q

# Seed + evolve offline (mongomock)
python -m scripts.run_evolve --offline --memory-db --rounds 1

# Baseline vs guided on test split
python -m scripts.run_baseline --offline --memory-db

# Demo manifest for recording
python -m scripts.export_demo --memory-db
```

## Production (MongoDB Atlas + OpenRouter)

1. Copy `.env.example` → `.env` and fill in:

   - `MONGODB_URI` — Atlas cluster connection string
   - `OPENROUTER_API_KEY` — solver / guidance / refiner
   - `OPENAI_API_KEY` — embeddings for Vector Search on edges

2. Create Atlas **Vector Search** index on `edges.embedding`:

   - Index name: `edge_situation_idx`
   - Path: `embedding`
   - Dimensions: `1536` (for `text-embedding-3-small`) or match your model
   - Filter field: `graph_version`

3. Seed G0:

   ```bash
   python -m scripts.seed_atlas --reset
   ```

4. Start API:

   ```bash
   export $(grep -v '^#' .env | xargs)  # or use direnv
   unset EVOGRAPH_OFFLINE EVOGRAPH_MEMORY_DB
   python -m api.main
   # or: evograph-api
   ```

5. Start dashboard (separate terminal):

   ```bash
   cd dashboard && npm install && npm run dev
   ```

   Open http://localhost:3000

## API

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/run` | Run one task episode |
| `POST` | `/evolve/round` | One evolution round |
| `GET` | `/graph` | Live or `?version=N` graph |
| `GET` | `/graph/versions` | Version history |
| `GET` | `/graph/diff?from=0&to=1` | Graph diff |
| `GET` | `/metrics` | Aggregated scores by version |
| `GET` | `/traces?task_id=&version=` | Episode traces |
| `WS` | `/ws/live` | step / block / score / commit events |

Offline mode: set `EVOGRAPH_OFFLINE=true` and `EVOGRAPH_MEMORY_DB=true` for local demo without API keys.

## Demo recording script

1. Show G0 skeleton in dashboard.
2. Run `test-refund-001` on v0 — fails (unsafe refund hits World policy).
3. Click **Evolve one round** — enforced `verify_identity` edges appear (red).
4. Re-run same task — passes after harness block + recovery.
5. Open enforced edge JSON — show `condition` / `pitfalls` / `enforced: true`.
6. Metrics panel — test mean score increases on held-out split.

## Project layout

```
env/          Acme Support Desk world + 40 tasks
graph/        Schema, Atlas store, localize, enforce, cache
harness/      Solver, guidance, refiner, evolution
api/          FastAPI + WebSocket
dashboard/    Next.js live UI
scripts/      seed, baseline, evolve, export_demo
tests/        167 pytest cases
```

## Definition of done

- [x] Vanilla baseline numbers on test split (`scripts/run_baseline.py`)
- [x] Evolution improves held-out test mean (offline: 0.1 → 0.9)
- [x] Enforced block fires before World mutation
- [x] Guidance cache hits on second pass
- [x] Rejected candidates never become live
- [x] Dashboard shows graph, trace, metrics, live events

See `PLAN.md` for the full implementation spec.
