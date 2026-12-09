# EvoGraph — live classroom demo (≈2 minutes)

## Scenario

**10 synthetic Acme support tasks** in `env/fixtures/classroom_demo_tasks.json`, stored in `data/classroom_demo.db`:

| Split | Count | Tasks | Behavior on graph **v0** |
|-------|------|-------|---------------------------|
| train | 4 | 3 refunds + 1 file | Agent skips `verify_identity` → **World policy failure** |
| val | 2 | Refund orders | Same (used by the evolution val gate) |
| test | 4 | 2 refunds + 1 file + 1 status | Refunds and the file task **fail**; status **passes** (control) |

**Round 1** commits **v1** and enforces `verify_identity → issue_refund`. Refund showcases then pass. `classroom-show-file-1` still fails, because get-file is not enforced yet.

**Round 2** commits **v2** and enforces the remaining protected allows: `verify_identity → get_file` and `verify_identity → cancel_order`. The file showcase passes.

Enforced edges are **solid green**. On v0 the three protected allows (refund, get file, cancel) are unenforced and drawn rose and dotted. The rule agent verifies before a protected tool once that tool’s edge is enforced, so a successful rerun usually shows verify then the tool and **no** `HARNESS_BLOCK`.

## Setup

Python 3.12+, a virtualenv, and `npm install` inside `dashboard/` (see the root `README.md`). Leave `NEXT_PUBLIC_API_URL` unset.

From the repo root, start the API on port **8000** and the dashboard on port **3000**. The watchdog forces the classroom database and fixture:

```bash
cd /path/to/evograph
bash scripts/dev_stack.sh
```

Open `http://127.0.0.1:3000`.

## One-command rehearsal (full arc)

Runs both evolve rounds and checks that refunds improve after round 1 and that the file task fails after round 1 and passes after round 2.

```bash
cd /path/to/evograph
source .venv/bin/activate
export EVOGRAPH_DB=./data/classroom_demo.db
export EVOGRAPH_TASKS_FIXTURE=env/fixtures/classroom_demo_tasks.json
python -m scripts.run_classroom_demo --json-out classroom_demo_manifest.json
```

**Reset to version 0** (wipes graph and execution history; refresh the dashboard afterward):

```bash
python -m scripts.run_classroom_demo --reset-only
```

## Spoken narration beats

1. **Hook** — “This agent uses a **procedural graph** in SQLite, not a giant prompt. Watch the graph version and traces.” If the header is not **v0**, run `--reset-only` and refresh.

2. **Baseline — refund-one fails** — The task list shows **10 tasks** (4 train, 2 validation, 4 test). Run **`classroom-show-refund-1`**. Refund is attempted without verify → **score 0**, policy failure. Protected arrows are rose and dotted.

3. **First evolve** — Click **Evolve one round**. The graph commits **v1**. `verify_identity → issue_refund` turns **solid green**.

4. **Refund-two passes** — Run **`classroom-show-refund-2`** (and refund-one again if you want the before/after). **Score 1**. The trace shows verify, then refund. A harness block usually does not appear, because the agent verifies before the tool.

5. **File-one still fails** — Run **`classroom-show-file-1`**. Get-file is still unenforced on v1 → **score 0**.

6. **Second evolve** — Click **Evolve one round** again. The graph commits **v2**. Get-file and cancel are enforced and drawn **solid green**, along with refund.

7. **File-one passes** — Re-run **`classroom-show-file-1`**. **Score 1**, with verify before get-file. Again, expect no visible block.

8. **Close** — “The graph mutated under a val gate. All of this is in `data/classroom_demo.db`.” `--reset-only` returns the live graph to v0.

Optional control: **`classroom-show-status-1`** passes on v0. It does not need verify.

## Dashboard checklist

- [ ] After `--reset-only`, live graph is **v0** and refund / get-file / cancel arrows are rose and dotted
- [ ] Task list shows **10** tasks
- [ ] `classroom-show-refund-1` scores 0 on v0
- [ ] First evolve commits **v1**; refund edge is solid green; `classroom-show-refund-2` scores 1
- [ ] `classroom-show-file-1` still scores 0 on v1
- [ ] Second evolve commits **v2**; file edge is solid green; `classroom-show-file-1` scores 1
- [ ] Successful reruns show verify before the protected tool, usually with no harness block

## Primary click targets

- `classroom-show-refund-1` — fails on v0; passes after the first evolve
- `classroom-show-refund-2` — second refund; passes on v1
- `classroom-show-file-1` — invoice PDF; fails on v0 and **v1**; passes after the **second** evolve (`verify_identity → get_file`)
- `classroom-show-status-1` — control that passes on v0
