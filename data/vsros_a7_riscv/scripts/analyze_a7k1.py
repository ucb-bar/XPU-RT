#!/usr/bin/env python3
"""A7 vendor arm vs the K1 XPU-RT primary (per-family primary cells, A16 static walker, SCHED_OTHER), paired arbiter runs.
Vendor: k3/scripts/analyze.py ros() on the trace (rdtime 24 MHz, the K1 timebase); XPU-RT: k1/scripts/parse_run.py
(cpsat arm) on the walker stdout; both against the cell's K1 spec. Ratio = median A(vendor) / median A(XPU-RT), 95 %
percentile bootstrap (10 000). Misses: 5-run totals.  -> results/k1/cells_cpsat_existing_rt.csv, runs_a7k1.csv"""
import csv, glob, json, os, statistics, subprocess, sys
import numpy as np
A = "/scratch2/dima/vsros_sweep/a7_riscv"; K = "/scratch2/dima/vsros_sweep/k1"; OUT = f"{A}/results/k1"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, "/scratch2/dima/vsros_sweep/k3/scripts"); import analyze as K3
# t0 = run epoch (coordinator [D] via K1, 2026-11-30): the harness trace carries "t0 <tick>" (barrier release, instance 0 of every
# periodic net released there), so A = max aperiodic end - t0.  A7_T0=min gives the old reading (min start); misses are
# release-relative and unaffected.  XPU-RT side: K1 parse_run.py (epoch by default, PARSE_T0=min for the old reading).
T0MIN = os.environ.get("A7_T0") == "min"; SUF = "_t0min" if T0MIN else ""
def ros(prefix, spec):
    r = K3.ros(prefix, spec)
    if T0MIN: return r
    t0 = None; aend = 0; aper = {n for n, v in spec["networks"].items() if "period" not in v}
    for l in open(prefix + ".trace.txt"):
        x = l.split()
        if x[0] == "t0": t0 = int(x[1])
        elif x[0] == "inst" and x[1] in aper: aend = max(aend, int(x[5]))
    r["A"] = (aend - t0) / K3.TPS * 1e3; return r
CELL = {"3net": "k1a24_3net_full", "control_mix": "k1a24_control_mix_full", "saturation": "k1a26_saturation_full",
        "perception_heavy": "k1a26_perception_heavy_full", "bimodal": "k1a26_bimodal_full", "depth_contended": "k1a26_depth_contended_full",
        "tight_loop_hot": "k1a8_tight_loop_hot_full", "scale_ladder": "k1a8_scale_ladder_full"}
A30 = "/scratch2/dima/vsros_sweep/a30_k1/arb/out"
# (dir, prefix, vendor arm, xpurt arm, source label) per family; default = own a7k1 runs.  k1a26 round (Q410): perception_heavy own
# a7k1a26 5+5; saturation/depth_contended/bimodal from the A30 rotated 3-arm blocks.  SENS = earlier k1a25-paired runs.
SRC = {f: (f"{A}/arb/out", "a7k1", "vendor", "xpurt", "paired A7 arbiter runs") for f in CELL}
SRC["perception_heavy"] = (f"{A}/arb/out", "a7k1a26", "vendor", "xpurt", "paired A7 arbiter runs")
for f in ("saturation", "depth_contended", "bimodal"): SRC[f] = (A30, "a30k1", "vendor", "codegen", "pairs from A30 rotated 3-arm blocks")
SENS = {f: (f"k1a25_{f}_full", (f"{A}/arb/out", "a7k1", "vendor", "xpurt", "paired A7 arbiter runs (k1a25 sensitivity)"))
        for f in ("saturation", "perception_heavy", "bimodal", "depth_contended")}
# Invalid cells (coordinator 2026-11-30): binary never passed the K1 golden gate (session stopped at the gate on a fetch
# loss), superseded by k1a26.  Runs stay on disk; no pairing, no ratio, not in runs_a7k1.csv.
INVALID = {"k1a25_bimodal_full": "invalid: ungated superseded binary (xpurtcp_k1a25_bimodal_full never passed the K1 golden gate; superseded by k1a26_bimodal_full); runs kept on disk, not paired"}
def ok(d, n):
    if d.startswith(A): return os.path.exists(f"{A}/arb/done/{n}")
    try: return "rc=0" in open(f"{d}/{n}/{n}.stdout").read()
    except OSError: return False
def hung(d, n):
    if d.startswith(A): return True  # own runs: no DONE = no completion (timeout/hang or killed before fetch)
    try: t = open(f"{d}/{n}/{n}.stdout").read()
    except OSError: return False
    return "rc=124" in t or "rc=137" in t
cols = "platform,family,config,solve_status,ratio,ci_lo,ci_hi,a_ros_med,a_xpurt_med,n_ros,n_xpurt,note,xpurt_miss,xpurt_periodic,ros_miss,ros_periodic".split(",")
sel = json.load(open(f"{A}/results/a17_k1_selection.json"))
def cell(f, c, src, runs):
    D, P, va_, xa_, lab = src
    if c in INVALID: return dict(platform="K1", family=f, config="full", solve_status="", note=INVALID[c])
    sp = f"{K}/xpurt/data/toplevel/vsros_k1/networks_{c}.json"; S = json.load(open(sp)); V, X = [], []; hangs = tried = 0
    for d in sorted(glob.glob(f"{D}/{P}_{f}_{va_}_b*")):
        n = os.path.basename(d); tried += 1
        if ok(D, n):
            r = ros(f"{d}/{n}", S); V.append(r); runs.append(dict(cell=c, run=n, arm="vendor", A_ms=r["A"], miss=r["miss"], declared=r["declared"]))
        elif hung(D, n): hangs += 1
    for d in sorted(glob.glob(f"{D}/{P}_{f}_{xa_}_b*")):
        n = os.path.basename(d)
        if not ok(D, n): continue
        j = json.loads(subprocess.run(["env", f"PARSE_T0={'min' if T0MIN else ''}", "/scratch2/dima/k3_rt/venv/bin/python", f"{K}/scripts/parse_run.py", sp, "cpsat", f"{d}/{n}.stdout", n, c],
                                      capture_output=True, text=True).stdout)
        if not j.get("ok"): continue
        miss = sum(j["misses"].values()); per = sum(v[1] for v in j["delivered"].values()); und = sum(v[1] - v[0] for v in j["delivered"].values())
        X.append(dict(A=j["A_ms"], miss=miss + und, periodic=per)); runs.append(dict(cell=c, run=n, arm="xpurt", A_ms=j["A_ms"], miss=miss + und, declared=per))
    nets = ";".join(f"{n}={sel[n]['precision']} {sel[n]['runtime']}" for n in S["networks"])
    st = open(f"{K}/bins/{c}/cpsat_status.txt").read().strip() if os.path.exists(f"{K}/bins/{c}/cpsat_status.txt") else ""
    row = dict(platform="K1", family=f, config="full", solve_status=st,
               note=f"A7 vendor arm (vendor ORT 1.24.2+spacemit.a1 / SpaceMIT EP 2.0.7, EP workers on harts 0-3, node threads unpinned; A17 selection: {nets}) vs K1 XPU-RT primary {c} (A16 static walker, SCHED_OTHER), {lab}")
    if V and X:
        va, xa = [r["A"] for r in V], [r["A"] for r in X]; lo, hi = K3.boot(va, xa)
        row.update(ratio=f"{statistics.median(va) / statistics.median(xa):.4f}", ci_lo=f"{lo:.4f}", ci_hi=f"{hi:.4f}",
                   a_ros_med=f"{statistics.median(va):.3f}", a_xpurt_med=f"{statistics.median(xa):.3f}", n_ros=len(V), n_xpurt=len(X),
                   xpurt_miss=sum(r["miss"] for r in X), xpurt_periodic=sum(r["periodic"] for r in X),
                   ros_miss=sum(r["miss"] for r in V), ros_periodic=sum(r["declared"] for r in V))
        und = sum(r["declared"] - r["delivered"] for r in V)
        if und: row["note"] += f"; vendor undelivered {und}"
    else: row["note"] += "; pending"
    if hangs: row["note"] += f"; vendor runs not completed {hangs}/{tried} (hang/timeout, counted as outcome, not in A)"
    return row
rows, runs, srows = [], [], []
for f, c in CELL.items(): rows.append(cell(f, c, SRC[f], runs))
for f, (c, src) in SENS.items(): srows.append(cell(f, c, src, runs))
with open(f"{OUT}/cells_cpsat_existing_rt_k1a25_sens{SUF}.csv", "w") as fh:
    w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(srows)

with open(f"{OUT}/cells_cpsat_existing_rt{SUF}.csv", "w") as fh:
    w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)
if runs:
    with open(f"{OUT}/runs_a7k1{SUF}.csv", "w") as fh:
        w = csv.DictWriter(fh, list(runs[0].keys())); w.writeheader(); w.writerows(runs)
for r in rows + [dict(r, family=r["family"] + "[k1a25]") for r in srows]: print(r["family"], r.get("ratio"), r.get("ci_lo"), r.get("ci_hi"), r.get("a_ros_med"), r.get("a_xpurt_med"), r.get("n_ros"), r.get("n_xpurt"), r.get("xpurt_miss"), r.get("xpurt_periodic"), r.get("ros_miss"), r.get("ros_periodic"))
