#!/usr/bin/env python3
"""A7 vendor arm vs the A9 K3 XPU-RT primary (paired arbiter runs): metric A per run with the unchanged parsers
(vendor: k3/scripts/analyze.py ros(); XPU-RT: a9_k3/scripts/analyze.py run_x()), the A9 specs (a9_k3/work/specs), ratio =
median A(vendor) / median A(XPU-RT), 95 % percentile bootstrap (10 000). Misses: 5-run totals (XPU-RT: late + undelivered,
as A9's run_x; vendor: late, undelivered reported).  -> results/k3_a9/{runs_a7a9.csv, cells_cpsat_existing_rt_a9.csv}"""
import csv, glob, json, os, statistics, sys
import numpy as np
A = "/scratch2/dima/vsros_sweep/a7_riscv"; OUT = f"{A}/results/k3_a9"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, "/scratch2/dima/vsros_sweep/k3/scripts"); import analyze as K
# Vendor arm t0 = run epoch ("t0 <tick>" in the harness trace), as on K1 (coordinator [D], 2026-11-30); A7_T0=min = old reading.
# XPU-RT side is A9's run_x() unchanged (its t0 convention is the A9 agent's call).
T0MIN = os.environ.get("A7_T0") == "min"
def ros(prefix, spec):
    r = K.ros(prefix, spec)
    if T0MIN: return r
    t0 = None; aend = 0; aper = {n for n, v in spec["networks"].items() if "period" not in v}
    for l in open(prefix + ".trace.txt"):
        x = l.split()
        if x[0] == "t0": t0 = int(x[1])
        elif x[0] == "inst" and x[1] in aper: aend = max(aend, int(x[5]))
    r["A"] = (aend - t0) / K.TPS * 1e3; return r
argv = sys.argv; sys.argv = [argv[0]]; sys.path.insert(0, "/scratch2/dima/vsros_sweep/a9_k3/scripts"); import importlib
A9 = importlib.import_module("analyze") if False else None
import importlib.util
sp = importlib.util.spec_from_file_location("a9an", "/scratch2/dima/vsros_sweep/a9_k3/scripts/analyze.py"); A9 = importlib.util.module_from_spec(sp); sp.loader.exec_module(A9)
cells = ["3net", "bimodal", "control_mix", "depth_contended", "perception_heavy", "saturation", "scale_ladder", "tight_loop_hot"]
cols = "platform,family,config,solve_status,ratio,ci_lo,ci_hi,a_ros_med,a_xpurt_med,n_ros,n_xpurt,note,xpurt_miss,xpurt_periodic,ros_miss,ros_periodic".split(",")
rows, runs = [], []
sel = json.load(open(f"{A}/results/a17_k3_selection.json"))
for c in cells:
    S = A9.spec(c); V, X = [], []
    for d in sorted(glob.glob(f"{A}/arb/out/a7p_{c}_vendor_b*")):
        n = os.path.basename(d)
        if not os.path.exists(f"{A}/arb/done/{n}"): continue
        r = ros(f"{d}/{n}", S); V.append(r); runs.append(dict(cell=c, run=n, arm="vendor", A_ms=r["A"], miss=r["miss"], delivered=r["delivered"], declared=r["declared"]))
    for d in sorted(glob.glob(f"{A}/arb/out/a7p_{c}_xpurt_b*")):
        n = os.path.basename(d)
        if not os.path.exists(f"{A}/arb/done/{n}"): continue
        r = A9.run_x(f"{d}/out", c, n)
        if not r["valid"]: continue
        X.append(r); runs.append(dict(cell=c, run=n, arm="xpurt", A_ms=r["A_ms"], miss=r["miss"], delivered="", declared=r["periodic"]))
    nets = ";".join(f"{n}={sel[n]['precision']} {sel[n]['runtime']}" for n in S["networks"])
    row = dict(platform="K3", family=c, config="full", solve_status=A9.solve_status(c),
               note=f"A7 vendor arm (A17 selection: {nets}) vs A9 k3ir XPU-RT primary (A3 solver, CP-SAT warm-best tables), paired arbiter runs")
    if V and X:
        va, xa = [r["A"] for r in V], [r["A_ms"] for r in X]; lo, hi = A9.boot(va, xa)
        row.update(ratio=f"{statistics.median(va) / statistics.median(xa):.4f}", ci_lo=f"{lo:.4f}", ci_hi=f"{hi:.4f}",
                   a_ros_med=f"{statistics.median(va):.3f}", a_xpurt_med=f"{statistics.median(xa):.3f}", n_ros=len(V), n_xpurt=len(X),
                   xpurt_miss=sum(r["miss"] for r in X), xpurt_periodic=sum(r["periodic"] for r in X),
                   ros_miss=sum(r["miss"] for r in V), ros_periodic=sum(r["declared"] for r in V))
        und = sum(r["declared"] - r["delivered"] for r in V)
        if und: row["note"] += f"; vendor undelivered {und}"
    else:
        row["note"] += "; pending"
    rows.append(row)
with open(f"{OUT}/cells_cpsat_existing_rt_a9.csv", "w") as f:
    w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
if runs:
    with open(f"{OUT}/runs_a7a9.csv", "w") as f:
        w = csv.DictWriter(f, list(runs[0].keys())); w.writeheader(); w.writerows(runs)
for r in rows: print(r["family"], r.get("ratio"), r.get("ci_lo"), r.get("ci_hi"), r.get("a_ros_med"), r.get("a_xpurt_med"), r.get("n_ros"), r.get("n_xpurt"), r.get("xpurt_miss"), r.get("xpurt_periodic"), r.get("ros_miss"), r.get("ros_periodic"))
