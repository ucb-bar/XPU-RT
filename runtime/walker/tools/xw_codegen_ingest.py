#!/usr/bin/env python3
"""MMTABLE from a ModelBlaster codegen walker build: the generated schedule table (pipeline/ingest_xpurt_schedule.py,
<sched>.c) and the static walker's program (<sched>_program.json, --static-program-json), for the codegen executor.

  xw_codegen_ingest.py SCHED.c PROGRAM.json OUT.txt [--hyper-ms H] [--epochs 1]

Mapping (one entry per scheduled dispatch, in the static program's per-worker order):
  node = network, job = (network, instance), unit range = [dispatch_id, dispatch_id + 1) of the network's
  DISPATCH_FNS table, cpus = the program's gang harts (gang master + slices) or the worker's hart, root = the
  program's `gated` flag (the static walker gates graph roots), preds = the table's data deps and time_dep plus the
  program's wait edges with their epoch offsets (instance-order edges), impl 0 (one backend per network in these builds).
Lists: hart h's list = its worker's items in program order (gang slices as helper items); the canonical walker then
walks each hart in the same order as the static walker (without its run-ahead).
"""
import argparse
import json
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("sched_c"); ap.add_argument("program"); ap.add_argument("out")
ap.add_argument("--hyper-ms", type=float, default=0.0, help="0: the horizon (max start + duration, ms)")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--warm", type=int, default=0)
ap.add_argument("--op-count", default="", help="NET=OP_COUNT,... (unit of the zero-cost entries); default: max dispatch_id + 1")
A = ap.parse_args()

src = open(A.sched_c).read()
arrays = {m.group(1): [int(x) for x in m.group(2).replace(" ", "").split(",") if x]
          for m in re.finditer(r"static const int (\w+)\[\] = \{([^}]*)\};", src)}
rows = []
for m in re.finditer(r"\{ \.entry_id = (\d+), \.network = \"(\w+)\", \.instance = (\d+), \.dispatch_id = (-?\d+),.*?"
                     r"\.hart = (-?\d+), \.start_time_ms = ([-0-9.e]+)f, \.duration_ms = ([-0-9.e]+)f, "
                     r"\.n_deps = (\d+), \.deps = (\w+), \.time_dep_entry_id = (-?\d+), \.n_harts = (\d+), "
                     r"\.harts = (\w+)", src):
    eid, net, inst, did, hart, st, du, nd, deps, td, nh, harts = m.groups()
    rows.append(dict(id=int(eid), net=net, inst=int(inst), did=int(did), hart=int(hart), start=float(st),
                     dur=float(du), deps=arrays.get(deps, []) if deps != "NULL" else [], td=int(td)))
rows.sort(key=lambda r: r["id"])
# zero-cost IR ops (dispatch_id -1: chunk / view nodes, no kernel) stay as sync points on a no-op unit: index
# OP_COUNT of the network (the driver appends a no-op to each DISPATCH_FNS table); --op-count NET=N gives N
NOP = dict(kv.split("=") for kv in (A.op_count or "").split(",") if kv)
assert [r["id"] for r in rows] == list(range(len(rows))), "table ids"
P = json.load(open(A.program))
assert P["n_entries"] == len(rows), (P["n_entries"], len(rows))
gangs = P["gangs"]
cpus = {}
gated = {}
pos = {}                                       # (worker index, position) -> entry
for wi, w in enumerate(P["workers"]):
    for k, it in enumerate(w["items"]):
        pos[(wi, k)] = it["entry"]
        e = it["entry"]
        if it["kind"] in (0, 1):               # 0 single, 1 gang master
            cpus[e] = gangs[it["gang"]]["harts"] if it["gang"] >= 0 else [w["hart"]]
            gated[e] = int(it.get("gated", 0))
missing = [r["id"] for r in rows if r["id"] not in cpus]
assert not missing, f"entries without a master item: {missing[:5]}"
waits = {r["id"]: set() for r in rows}
for wi, w in enumerate(P["workers"]):
    for it in w["items"]:
        if it["kind"] == 2:
            continue
        for wt in it.get("wait", []):
            waits[it["entry"]].add((pos[(wt["worker"], wt["pos"])], int(wt.get("eoff", 0))))
nets = sorted({r["net"] for r in rows})
jobs = {}
for r in rows:
    jobs.setdefault((r["net"], r["inst"]), len(jobs))
H = A.hyper_ms or max(r["start"] + r["dur"] for r in rows)
period = {}
for n in nets:
    ni = max(r["inst"] for r in rows if r["net"] == n) + 1
    period[n] = H / ni
lines = ["MMTABLE 1", f"# from {A.sched_c} + {A.program} (xw_codegen_ingest.py)",
         f"hyper_ms {H:.6f} epochs {A.epochs} warm {A.warm} dur_s 0.000", f"nodes {len(nets)}"]
for n in nets:
    lines.append(f"node {n} {n} {period[n]:.6f} {period[n]:.6f}")
lines.append(f"jobs {len(jobs)} entries {len(rows)}")
for r in rows:
    # data deps and time_dep: same epoch; the program's wait edges keep their epoch offset (1 = the previous
    # hyperperiod: the static walker's cyclic instance-order edges, active from the second epoch on)
    preds = sorted({(p, 0) for p in r["deps"]} | ({(r["td"], 0)} if r["td"] >= 0 else set()) | waits[r["id"]])
    assert len(preds) <= 6, f"entry {r['id']}: {len(preds)} preds"
    c = sorted(cpus[r["id"]])
    rel = period[r["net"]] * r["inst"]
    u = r["did"] if r["did"] >= 0 else int(NOP.get(r["net"], 1 + max(x["did"] for x in rows if x["net"] == r["net"])))
    lines.append(f"e {r['id']} {nets.index(r['net'])} {r['inst']} {max(r['did'], 0)} {jobs[(r['net'], r['inst'])]} {u} "
                 f"{u + 1} {r['start']:.6f} {r['dur']:.6f} {r['dur']:.6f} {rel:.6f} {rel + period[r['net']]:.6f} "
                 f"{gated[r['id']]} {len(c)} {' '.join(map(str, c))} {len(preds)} " + " ".join(f"{p} {o}" for p, o in preds))
lists = []
for w in P["workers"]:
    lists.append((w["hart"], [it["entry"] for it in w["items"]]))
lines.append(f"lists {len(lists)}")
for h, ids in sorted(lists):
    lines.append(f"l {h} {len(ids)} {' '.join(map(str, ids))}")
open(A.out, "w").write("\n".join(lines) + "\n")
print(f"{A.out}: {len(rows)} entries, {len(nets)} networks, {len(jobs)} jobs, H={H:.3f} ms, "
      f"{sum(gated.values())} gated, {sum(len(v) > 1 for v in cpus.values())} gang entries", file=sys.stderr)
