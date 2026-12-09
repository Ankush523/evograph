# EvoGraph — live classroom demo (≈2 minutes)

## Scenario

**10 synthetic Acme support tasks** in `env/fixtures/classroom_demo_tasks.json`:

| Split | Count | Behavior on graph **v0** |
|-------|------|---------------------------|
| train (3) | Refund orders | Agent skips `verify_identity` → **World policy failure** |
| val (2) | Refund orders | Same (used by evolution val gate) |
| test (3) | 2 refunds + 1 status | Refunds **fail**; status **passes** (control) |

After **one evolution round**, the refiner enforces existing `verify_identity → issue_refund` edges. On **v1**, the naive agent hits **HARNESS_BLOCK**, verifies, then succeeds — visible in SQLite (`enforcer_decision`, `execution`, `graph_version`).

## One-command rehearsal (full arc)

```bash
cd /Users/ankush/Developer/evograph
source .venv/bin/activate
export EVOGRAPH_TASKS_FIXTURE=env/fixtures/classroom_demo_tasks.json
python -m scripts.run_classroom_demo --json-out classroom_demo_manifest.json
```

**Before class — point API + dashboard at the demo DB:**

```bash
export EVOGRAPH_DB=./data/classroom_demo.db
export EVOGRAPH_TASKS_FIXTURE=env/fixtures/classroom_demo_tasks.json
# restart API + Next.js with these env vars
```

**Reset only** (you narrate while clicking in the UI):

```bash
python -m scripts.run_classroom_demo --reset-only
```

## Spoken narration beats (~90s)

1. **Hook (10s)** — “This agent uses a **procedural graph** in SQLite, not a giant prompt. Watch the graph version and traces — not slides.”

2. **Show baseline (20s)** — Open dashboard → task list shows **8 tasks**. Select **`classroom-show-refund-1`** → **Run**. Trace panel: refund attempted early → **score 0**, policy failure. Metrics: **v0** runs, failures in analytics → **failures** query.

3. **Control (10s)** — Run **`classroom-show-status-1`** — passes on v0 (no verify required). “Not every task needs the same path.”

4. **Evolve (25s)** — Click **Evolve one round** *or* run the script’s evolve step live. Graph jumps to **v1**; red **enforced** edges. Analytics → **blocks** and **evolution** show new version + enforcer rows.

5. **After (20s)** — Re-run **`classroom-show-refund-1`** and **`classroom-show-refund-2`**. Trace shows **HARNESS_BLOCK** then verify then refund → **score 1**. Metrics: mean score up on v1; failure count drops in analytics.

6. **Close (5s)** — “The graph **mutated** under a val gate; failures became training signal. All of this is in `data/classroom_demo.db`.”

## Dashboard checklist

- [ ] Graph **v0 → v1** in version selector  
- [ ] Trace: before/after on `classroom-show-refund-1`  
- [ ] Metrics: two rows (`graph_version` 0 and 1)  
- [ ] Analytics → **evolution**, **failures**, **blocks**

## Primary click targets

- `classroom-show-refund-1` — main before/after refund  
- `classroom-show-refund-2` — second refund  
- `classroom-show-file-1` — invoice PDF; fails on v0 and **v1**; passes after **second** evolve (verify→`get_file`)
- `classroom-show-status-1` — control that passes on v0  