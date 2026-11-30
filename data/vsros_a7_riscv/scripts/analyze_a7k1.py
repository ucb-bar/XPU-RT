#!/usr/bin/env python3
"""A7 vendor arm vs the K1 XPU-RT primary (per-family primary cells, A16 static walker, SCHED_OTHER), paired arbiter runs.
Vendor: k3/scripts/analyze.py ros() on the trace (rdtime 24 MHz, the K1 timebase); XPU-RT: k1/scripts/parse_run.py
(cpsat arm) on the walker stdout; both against the cell's K1 spec. Ratio = median A(vendor) / median A(XPU-RT), 95 %
percentile bootstrap (10 000). Misses: 5-run totals.  -> results/k1/cells_cpsat_existing_rt.csv, runs_a7k1.csv"""
import csv, glob, json, os, statistics, subprocess, sys
import numpy as np
A = "/scratch2/dima/vsros_sweep/a7_riscv"; K = "/scratch2/dima/vsros_sweep/k1"; OUT = f"{A}/results/k1"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, "/scratch2/dima/vsros_sweep/k3/scripts"); import analyze as K3
CELL = {"3net": "k1a24_3net_full", "control_mix": "k1a24_control_mix_full", "saturation": "k1a25_saturation_full",
        "perception_heavy": "k1a25_perception_heavy_full", "bimodal": "k1a25_bimodal_full", "depth_contended": "k1a25_depth_contended_full",
        "tight_loop_hot": "k1a8_tight_loop_hot_full", "scale_ladder": "k1a8_scale_ladder_full"}
cols = "platform,family,config,solve_status,ratio,ci_lo,ci_hi,a_ros_med,a_xpurt_med,n_ros,n_xpurt,note,xpurt_miss,xpurt_periodic,ros_miss,ros_periodic".split(",")
sel = json.load(open(f"{A}/results/a17_k1_selection.json")); rows, runs = [], []
for f, c in CELL.items():
    sp = f"{K}/xpurt/data/toplevel/vsros_k1/networks_{c}.json"; S = json.load(open(sp)); V, X = [], []
    for d in sorted(glob.glob(f"{A}/arb/out/a7k1_{f}_vendor_b*")):
        n = os.path.basename(d)
        if os.path.exists(f"{A}/arb/done/{n}"):
            r = K3.ros(f"{d}/{n}", S); V.append(r); runs.append(dict(cell=c, run=n, arm="vendor", A_ms=r["A"], miss=r["miss"], declared=r["declared"]))
    for d in sorted(glob.glob(f"{A}/arb/out/a7k1_{f}_xpurt_b*")):
        n = os.path.basename(d)
        if not os.path.exists(f"{A}/arb/done/{n}"): continue
        j = json.loads(subprocess.run(["/scratch2/dima/k3_rt/venv/bin/python", f"{K}/scripts/parse_run.py", sp, "cpsat", f"{d}/{n}.stdout", n, c],
                                      capture_output=True, text=True).stdout)
        if not j.get("ok"): continue
        miss = sum(j["misses"].values()); per = sum(v[1] for v in j["delivered"].values()); und = sum(v[1] - v[0] for v in j["delivered"].values())
        X.append(dict(A=j["A_ms"], miss=miss + und, periodic=per)); runs.append(dict(cell=c, run=n, arm="xpurt", A_ms=j["A_ms"], miss=miss + und, declared=per))
    nets = ";".join(f"{n}={sel[n]['precision']} {sel[n]['runtime']}" for n in S["networks"])
    st = open(f"{K}/bins/{c}/cpsat_status.txt").read().strip() if os.path.exists(f"{K}/bins/{c}/cpsat_status.txt") else ""
    row = dict(platform="K1", family=f, config="full", solve_status=st,
               note=f"A7 vendor arm (vendor ORT 1.24.2+spacemit.a1 / SpaceMIT EP 2.0.7, EP workers on harts 0-3, node threads unpinned; A17 selection: {nets}) vs K1 XPU-RT primary {c} (A16 static walker, SCHED_OTHER), paired arbiter runs")
    if V and X:
        va, xa = [r["A"] for r in V], [r["A"] for r in X]; lo, hi = K3.boot(va, xa)
        row.update(ratio=f"{statistics.median(va) / statistics.median(xa):.4f}", ci_lo=f"{lo:.4f}", ci_hi=f"{hi:.4f}",
                   a_ros_med=f"{statistics.median(va):.3f}", a_xpurt_med=f"{statistics.median(xa):.3f}", n_ros=len(V), n_xpurt=len(X),
                   xpurt_miss=sum(r["miss"] for r in X), xpurt_periodic=sum(r["periodic"] for r in X),
                   ros_miss=sum(r["miss"] for r in V), ros_periodic=sum(r["declared"] for r in V))
        und = sum(r["declared"] - r["delivered"] for r in V)
        if und: row["note"] += f"; vendor undelivered {und}"
    else: row["note"] += "; pending"
    rows.append(row)
with open(f"{OUT}/cells_cpsat_existing_rt.csv", "w") as fh:
    w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)
if runs:
    with open(f"{OUT}/runs_a7k1.csv", "w") as fh:
        w = csv.DictWriter(fh, list(runs[0].keys())); w.writeheader(); w.writerows(runs)
for r in rows: print(r["family"], r.get("ratio"), r.get("ci_lo"), r.get("ci_hi"), r.get("a_ros_med"), r.get("a_xpurt_med"), r.get("n_ros"), r.get("n_xpurt"), r.get("xpurt_miss"), r.get("xpurt_periodic"), r.get("ros_miss"), r.get("ros_periodic"))
