#!/usr/bin/env python3
"""results/cells*.csv + summary (columns: ratio/CI/medians/n/note; xpurt_miss, xpurt_periodic, ros_miss, ros_periodic =
TOTALS over the arm's runs of periodic misses / declared periodic instances; *_delivered = total delivered periodic instances) from results/runs.jsonl (PREDECLARE analysis).
Cell ratio = median A(ROS 2) / median A(XPU-RT); 95% CI = percentile bootstrap, 10 000 resamples
of the runs of each arm (independently, with replacement), ratio of medians. Seed 0.
Flags: XPU-RT periodic miss, ROS periodic misses / under-delivery, max_abs_err != 0."""
import json, csv, collections, statistics as st, math, random, sys, os
VS = "/scratch2/dima/vsros_sweep/k1"
MODE = sys.argv[1] if len(sys.argv) > 1 else "xpurt"   # xpurt | cpsat | cpsat_defros (A5)
XARM = "xpurt" if MODE == "xpurt" else "cpsat"
RARM = {"cpsat_defros": "rosdef", "cpsat_tunedros": "rostuned"}.get(MODE, "ros")
INP = {"xpurt": "runs.jsonl", "cpsat": "runs_cpsat.jsonl", "cpsat_defros": "runs_cpsat_defros.jsonl", "cpsat_tunedros": "runs_cpsat_tunedros.jsonl"}[MODE]
OUTP = {"xpurt": "cells.csv", "cpsat": "cells_cpsat.csv", "cpsat_defros": "cells_cpsat_default_ros.csv", "cpsat_tunedros": "cells_cpsat_tuned_ros.csv"}[MODE]
runs = [json.loads(l) for l in open(f"{VS}/results/{INP}") if l.strip()]
by = collections.defaultdict(lambda: collections.defaultdict(dict))
for r in runs:
    if not r.get("ok"):
        continue
    b = str(r["rep"]).rstrip("r")       # a retry replaces its failed block
    by[r["cell"]][r["arm"]][b] = r
rng = random.Random(0)
rows = []
for cell in sorted(by):
    x = [v["A_ms"] for v in by[cell][XARM].values()]
    y = [v["A_ms"] for v in by[cell][RARM].values()]
    if not x or not y:
        continue
    fam, cfg = cell[len("k1v_"):].rsplit("_", 1)
    ratio = st.median(y) / st.median(x)
    bs = sorted(st.median(rng.choices(y, k=len(y))) / st.median(rng.choices(x, k=len(x))) for _ in range(10000))
    lo, hi = bs[249], bs[9749]
    notes = []
    for arm, lab in ((XARM, "XPU-RT" if XARM == "xpurt" else "XPU-RT(CP-SAT)"), (RARM, {"ros": "ROS", "rosdef": "default-ROS", "rostuned": "tuned-ROS"}[RARM])):
        rr = list(by[cell][arm].values())
        mis = sum(sum(v["misses"].values()) for v in rr)
        if mis:
            notes.append(f"{lab} periodic misses {mis} over {len(rr)} runs")
        und = sorted({n for v in rr for n, (d, dec) in v["delivered"].items() if d < dec})
        lost = sorted({n for v in rr for n in v.get("absent_before_A", {})})
        if lost:
            notes.append(f"{lab} instances released before A absent {lost}")
        elif und:
            notes.append(f"{lab} trims periodic instances released after A (prune_periodic) {und}")
        errs = {k: e for v in rr for k, e in v["max_abs_err"].items() if e != 0}
        if errs:
            notes.append(f"{lab} max_abs_err {errs}")
    rows.append(dict(platform="k1", family=fam, config=cfg, ratio=round(ratio, 4), ci_lo=round(lo, 4),
                     ci_hi=round(hi, 4), a_ros_med=round(st.median(y), 3), a_xpurt_med=round(st.median(x), 3),
                     n_ros=len(y), n_xpurt=len(x), note="; ".join(notes)))
    # totals over the runs of each arm (5 + 5): misses, declared periodic instances, delivered instances
    def tot(arm):
        rr = list(by[cell][arm].values())
        mis = sum(sum(v["misses"].values()) for v in rr)
        dec = sum(sum(d for _, d in v["delivered"].values()) for v in rr)
        dl = sum(sum(d for d, _ in v["delivered"].values()) for v in rr)
        return mis, dec, dl
    m_, d_, l_ = tot(XARM); rows[-1].update(xpurt_miss=m_, xpurt_periodic=d_, xpurt_delivered=l_)
    m_, d_, l_ = tot(RARM); rows[-1].update(ros_miss=m_, ros_periodic=d_, ros_delivered=l_)
    if MODE == "cpsat_tunedros":
        pp = json.load(open(f"{VS}/bins/{cell}/tuned_placement.json"))
        rows[-1]["placement"] = " ".join(f"{m}:c{v['cluster']}h{'+'.join(map(str, v['harts']))}{'(shared)' if v['shared'] else ''}" for m, v in pp.items())
    if XARM == "cpsat":
        sp = f"{VS}/bins/{cell}/cpsat_solve_status.txt"
        rows[-1]["solve_status"] = open(sp).read().strip() if os.path.exists(sp) else ""
cols = "platform,family,config,ratio,ci_lo,ci_hi,a_ros_med,a_xpurt_med,n_ros,n_xpurt,note".split(",") + ["xpurt_miss", "xpurt_periodic", "ros_miss", "ros_periodic", "xpurt_delivered", "ros_delivered"] + (["placement"] if MODE == "cpsat_tunedros" else []) + (["solve_status"] if XARM == "cpsat" else [])
with open(f"{VS}/results/{OUTP}", "w", newline="") as f:
    w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['family']:18s} {r['config']:6s} {r['ratio']:.3f} [{r['ci_lo']:.3f},{r['ci_hi']:.3f}] ros={r['a_ros_med']:.2f} xpu={r['a_xpurt_med']:.2f} n={r['n_ros']}/{r['n_xpurt']} {r['note']}")
for cfg in ("hetero", "quad", None):
    rr = [r["ratio"] for r in rows if cfg is None or r["config"] == cfg]
    if rr:
        print(f"{cfg or 'all'}: cells={len(rr)} geomean={math.exp(sum(map(math.log, rr))/len(rr)):.4f} median={st.median(rr):.4f}")
