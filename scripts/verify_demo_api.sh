#!/usr/bin/env bash
# Smoke: reset → run → evolve → run without restarting servers.
set -euo pipefail
API="${API_URL:-http://127.0.0.1:8000}"
TASK=classroom-show-refund-1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

curl -sf "${API}/health" >/dev/null

export EVOGRAPH_TASKS_FIXTURE=env/fixtures/classroom_demo_tasks.json
.venv/bin/python -m scripts.run_classroom_demo --reset-only >/dev/null

python3 <<PY
import json, urllib.request
API="$API"
TASK="$TASK"
PROT={"issue_refund","get_file","cancel_order"}

def get(p):
    with urllib.request.urlopen(API+p) as r: return json.load(r)
def post(p,b):
    req=urllib.request.Request(API+p,data=json.dumps(b).encode(),headers={"Content-Type":"application/json"},method="POST")
    with urllib.request.urlopen(req) as r: return json.load(r)

g=get("/graph")
assert g["version"]==0
assert sum(1 for e in g["edges"] if e.get("relation")=="ALLOWS" and e.get("to") in PROT and not e.get("enforced"))==3
r1=post("/run",{"task_id":TASK,"use_guidance":True})
assert r1["score"]==0.0, r1
ev=post("/evolve/round",{})
assert ev["status"]=="committed", ev
g2=get("/graph")
assert g2["version"]==1
r2=post("/run",{"task_id":TASK,"use_guidance":True})
assert r2["score"]==1.0, r2
m=get("/metrics")
print("ok reset→run→evolve→run", "v0_mean", [x for x in m["by_version"] if x["graph_version"]==0][0]["mean_score"], "v1_mean", [x for x in m["by_version"] if x["graph_version"]==1][0]["mean_score"])
PY

echo "verify_demo_api: passed"