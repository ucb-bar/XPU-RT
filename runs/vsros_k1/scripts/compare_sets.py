#!/usr/bin/env python3
"""Per-cell comparison: pre-A1 auto (unreported sensitivity), A1 auto (sensitivity), A1 CP-SAT warm-best (A3 primary),
plus the published K1 panel (k1_ratios_joint.json). Writes results/compare_sets.csv."""
import csv, json, math, os
VS = "/scratch2/dima/vsros_sweep/k1"
def load(p):
    return {(r["family"], r["config"]): r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}
pre, a1, cp = load(f"{VS}/results_preA1/cells.csv"), load(f"{VS}/results/cells.csv"), load(f"{VS}/results/cells_cpsat.csv")
pub = {(d["fam"], d["cfg"]): d["ratio"] for d in json.load(open("/scratch/dima/rose-infra/RoSE/experiments/paper/k1_ratios_joint.json"))}
keys = sorted(set(pre) | set(a1) | set(cp))
rows = []
f = lambda d, k, c: d[k][c] if k in d else ""
for k in keys:
    rows.append({"family": k[0], "config": k[1], "published_joint": round(pub[k], 4) if k in pub else "",
                 "preA1_auto": f(pre, k, "ratio"), "A1_auto": f(a1, k, "ratio"),
                 "A1_cpsat_warmbest": f(cp, k, "ratio"), "A1_cpsat_ci": f"[{cp[k]['ci_lo']},{cp[k]['ci_hi']}]" if k in cp else "",
                 "a_xpurt_auto_ms": f(a1, k, "a_xpurt_med"), "a_xpurt_cpsat_ms": f(cp, k, "a_xpurt_med"),
                 "a_ros_A1_ms": f(a1, k, "a_ros_med"), "a_ros_cpsat_blocks_ms": f(cp, k, "a_ros_med")})
with open(f"{VS}/results/compare_sets.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['family']:17s} {r['config']:6s} pub={str(r['published_joint']):7s} preA1={r['preA1_auto']:7s} A1auto={r['A1_auto']:7s} A1cpsat={r['A1_cpsat_warmbest']:7s} {r['A1_cpsat_ci']}")
def gm(col, cfg=None):
    v = [float(r[col]) for r in rows if r[col] != "" and (cfg is None or r["config"] == cfg)]
    return (len(v), round(math.exp(sum(map(math.log, v)) / len(v)), 4)) if v else (0, None)
for col in ("published_joint", "preA1_auto", "A1_auto", "A1_cpsat_warmbest"):
    print(col, "all", gm(col), "hetero", gm(col, "hetero"), "quad", gm(col, "quad"))
