#!/usr/bin/env python3
"""A7 legged cells: per-run metric A and periodic late counts with k3_synth analyze.py's own run_ros / run_x (unchanged),
ratio = median A(A7 ROS 2) / median A(XPU-RT CP-SAT warm-best), 95 % percentile bootstrap (k3_synth boot, 10 000).
  analyze_legged.py -> results/k3_legged/{runs_existing_rt.csv, cells_cpsat_existing_rt.csv}"""
import csv, glob, json, os, statistics, sys
sys.argv = [sys.argv[0], "cpsat"]
sys.path.insert(0, "/scratch2/dima/vsros_sweep/k3_synth/scripts")
import analyze as K
A = "/scratch2/dima/vsros_sweep/a7_riscv/results/k3_legged"
runs = []
for d in sorted(glob.glob(f"{A}/runs/a7_*")):
    n = os.path.basename(d)
    if n.endswith("_lost") or not os.path.exists(f"{d}/DONE"): continue
    fam = "legged_nav" if "legged_nav" in n else "legged_vla"; arm = "ros" if "_ros_" in n else "xpurt"
    r = K.run_ros(d, fam, K.FAMS[fam]) if arm == "ros" else K.run_x(d, fam, K.FAMS[fam], n)
    runs.append(dict(run=n, family=fam, arm=arm, A_ms=r["A_ms"], valid=r["valid"],
                     late=sum(v["late"] for v in r["nodes"].values()), jobs=sum(v["jobs"] for v in r["nodes"].values()),
                     dropped=sum(v["dropped"] for v in r["nodes"].values()),
                     per_node=";".join(f"{k}:{v['late']}/{v['jobs']}" for k, v in sorted(r["nodes"].items()))))
with open(f"{A}/runs_existing_rt.csv", "w") as f:
    w = csv.DictWriter(f, list(runs[0].keys())); w.writeheader(); w.writerows(runs)
sel = json.load(open(f"{A}/selection_existing_rt.json"))
cols = "platform,family,config,solve_status,ratio,ci_lo,ci_hi,a_ros_med,a_xpurt_med,n_ros,n_xpurt,note,xpurt_miss,xpurt_periodic,ros_miss,ros_periodic".split(",")
rows = []
for fam, aper in K.FAMS.items():
    R = [r for r in runs if r["family"] == fam and r["arm"] == "ros" and r["valid"]]
    X = [r for r in runs if r["family"] == fam and r["arm"] == "xpurt" and r["valid"]]
    nodes = [n for n in sel.get("cells", {}).get(fam, [])]
    note = (f"A7 ROS 2 + best existing runtime (vendor ORT 1.24.2+spacemit.a1; one process per node; selection: "
            + "; ".join(f"{n}={sel['nets'][m]['runtime']} {sel['nets'][m]['precision']}" for n, m in sel["cells"][fam].items())
            + f"); aperiodic={aper}; XPU-RT = k3_synth k3ir mm walker on the CP-SAT warm-best tables, fresh runs")
    row = dict(platform="K3", family=fam, config="full", solve_status="OPTIMAL", note=note)
    if R and X:
        ra, xa = [r["A_ms"] for r in R], [r["A_ms"] for r in X]
        lo, hi = K.boot(ra, xa)
        row.update(ratio=f"{statistics.median(ra) / statistics.median(xa):.4f}", ci_lo=f"{lo:.4f}", ci_hi=f"{hi:.4f}",
                   a_ros_med=f"{statistics.median(ra):.3f}", a_xpurt_med=f"{statistics.median(xa):.3f}", n_ros=len(R), n_xpurt=len(X),
                   xpurt_miss=sum(r["late"] for r in X), xpurt_periodic=sum(r["jobs"] for r in X),
                   ros_miss=sum(r["late"] for r in R), ros_periodic=sum(r["jobs"] for r in R))
        dr = sum(r["dropped"] for r in R) + sum(r["dropped"] for r in X)
        if dr: row["note"] += f"; dropped instances {dr}"
    else:
        row["note"] += "; pending"
    rows.append(row)
with open(f"{A}/cells_cpsat_existing_rt.csv", "w") as f:
    w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
for r in rows: print({k: r.get(k) for k in ("family", "ratio", "ci_lo", "ci_hi", "a_ros_med", "a_xpurt_med", "n_ros", "n_xpurt", "xpurt_miss", "xpurt_periodic", "ros_miss", "ros_periodic")})
