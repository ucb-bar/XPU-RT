#!/usr/bin/env python3
"""per-entry duration and start lateness, run A vs run B on the same table: where does a tail come from?"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import csv, sys, statistics as st
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")), "runtime", "walker", "tools"))
import xw_table as xt
def load(run, table, node=None):
    T = xt.read_table(table); E = {e["id"]: e for e in T["ents"]}; nodes = [n["name"] for n in T["nodes"]]
    rows = list(csv.DictReader(open(f"{STUDY_ROOT}/vq_concurrent/out/runs/{run}.0.csv"))); t0 = int(rows[0]["t0_ns"])
    D, L = [], []
    for r in rows:
        ep = int(r["epoch"]); e = E[int(r["entry"])]
        if ep < T["warm"] or (node and nodes[e["node"]] not in node): continue
        D.append((int(r["end_ns"]) - int(r["start_ns"])) / 1e6 / e["dur"])
        L.append((int(r["start_ns"]) - t0) / 1e6 - ep * T["hyper_ms"] - e["start"])
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
    return {"dur/plan p50": round(q(D, .5), 3), "p99": round(q(D, .99), 3), "max": round(max(D), 2),
            "start lateness ms p50": round(q(L, .5), 3), "p99": round(q(L, .99), 3), "max ": round(max(L), 2)}
table = sys.argv[1]; nodes = sys.argv[2].split(",")
for run in sys.argv[3:]:
    print(run, load(run, table, nodes))
