#!/usr/bin/env python3
"""Compare an fid_sched FireSim run (uartlog) with the host prediction (gen.json from fid_sched_gen.py).

  python3 scripts/fid_sched_compare.py <gen_dir> <uartlog> [--out summary.json]
Per policy and task: jobs, miss / shed / degraded fractions, mean level; plus the runtime overhead counters."""
import argparse, json, re
import numpy as np

POL = ["overrun", "shed", "truncate"]
ap = argparse.ArgumentParser()
ap.add_argument("gen"); ap.add_argument("uart"); ap.add_argument("--out")
a = ap.parse_args()
g = json.load(open(f"{a.gen}/gen.json"))
txt = open(a.uart, errors="replace").read()
hdr = open(f"{a.gen}/ft_table.h").read()
tasks = re.search(r'ft_task_name\[FT_NTASK\] = \{([^}]*)\}', hdr).group(1).replace('"', "").replace(" ", "").split(",")
fixed = [int(x) for x in re.search(r"ft_fixed\[FT_NTASK\] = \{([^}]*)\}", hdr).group(1).split(",")]
plan = [[int(y) for y in r.strip("{} ").split(",")] for r in re.search(r"ft_plan\[FT_NMODE\]\[FT_NTASK\] = \{(.*)\};", hdr).group(1).split("}, {")]
seq = [int(x) for x in re.search(r"ft_mode_seq\[FT_NHP\] = \{([^}]*)\}", hdr).group(1).split(",")]
jobs = []
for line in re.findall(r"FT_JOBS;(.*)", txt):
    for rec in line.strip().split(";"):
        if rec:
            jobs.append([int(x) for x in rec.split(",")])
meta = dict(zip(*[iter(re.search(r"FT_META,(.*)", txt).group(1).strip().split(","))] * 2))
cal = re.findall(r"FT_CAL,(.*)", txt)
meas = {}
for p in range(3):
    meas[POL[p]] = {}
    for ti, t in enumerate(tasks):
        J = [j for j in jobs if j[0] == p and j[2] == ti]
        n = len(J)
        if not n:
            continue
        shed = sum(j[5] for j in J)
        miss = sum(1 for j in J if not j[5] and j[7] > j[8])
        deg = sum(1 for j in J if not j[5] and not fixed[ti] and j[4] < plan[seq[j[1]]][ti])
        lv = [j[4] for j in J if not j[5]]
        meas[POL[p]][t] = dict(n=n, miss=miss / n, shed=shed / n, degraded=deg / n, mean_level=float(np.mean(lv)) if lv else 0)
out = dict(meta=meta, cal=cal, measured=meas, predicted={p: {t: v for t, v in g["prediction"][p].items() if isinstance(v, dict)} for p in POL})
print("meta", meta)
for c in cal:
    print("cal", c.strip())
print(f"{'policy':9s} {'task':9s} | measured miss/shed/deg/lvl | predicted miss/shed/deg/lvl")
for p in POL:
    for t in tasks:
        m = meas[p].get(t); q = out["predicted"][p].get(t)
        if m and q:
            print(f"{p:9s} {t:9s} | {m['miss']:.3f} {m['shed']:.3f} {m['degraded']:.3f} {m['mean_level']:.2f} | "
                  f"{q['miss']:.3f} {q['shed']:.3f} {q['degraded']:.3f} {q['mean_level']:.2f}")
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
