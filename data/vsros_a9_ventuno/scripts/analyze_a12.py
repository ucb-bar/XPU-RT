#!/usr/bin/env python3
"""A12 paired VENTUNO session: metric A per run and misses for the five arms of every cell, paired ratios.

Arms (results_a12/<cell>/): x9_r<i>.1.csv (A9 XPU-RT walker, measured table after the warm-up table), x10_r<i>.1.csv
(A10 XPU-RT + QNN), rd_r<i>.csv (default ROS 2), rt_r<i>.csv (tuned ROS 2), r7_r<i>.csv (A7 vendor ROS 2).
Ratios (median A of the numerator arm / median A of the denominator arm; > 1 favours the denominator), each with a
percentile-bootstrap 95 % CI (10 000 resamples, seed 1): rd/x9, rt/x9 (our stack, primary), r7/x10 (scheduling only,
same vendor kernels), r7/x9 (whole stacks), x10/x9.
  analyze_a12.py  -> results_a12/<cell>/metrics.json, results/cells_a12_paired.csv
"""
import collections, csv, glob, json, math, os, re, sys
import numpy as np

A = "/scratch2/dima/vsros_sweep/a9_ventuno"
sys.path.insert(0, f"{A}/scripts")
import analyze_a9 as an  # noqa: E402

FAMS = ["3net", "control_mix", "depth_contended", "perception_heavy", "saturation", "scale_ladder", "tight_loop_hot",
        "legged_nav"]


def walker_run(path, spec, sched_counts):
    rows = list(csv.DictReader(open(path)))
    ep = [r for r in rows if r["epoch"] == "0"]
    if not ep:
        return None
    t0 = int(ep[0]["t0_ns"])
    nets = spec["networks"]
    aper = [n for n, v in nets.items() if not v.get("period")]
    run = [r for r in ep if r["status"] == "0"]
    t_min = min(int(r["start_ns"]) for r in run)
    a_end = [int(r["end_ns"]) for r in run if r["node"] in aper]
    inst = {}
    for r in ep:
        k = (r["node"], int(r["inst"]))
        p = inst.get(k, [True, 0])
        inst[k] = [p[0] and r["status"] == "0", max(p[1], int(r["end_ns"]))]
    per = {}
    for n, v in nets.items():
        if not v.get("period"):
            continue
        T, D, K0 = v["period"], v.get("window_duration", v["period"]), v["num_instances"]
        K = min(K0, sched_counts.get(n, K0))
        got = [(k, inst[(n, k)]) for k in range(K) if (n, k) in inst and inst[(n, k)][0]]
        miss = sum(1 for k, (ok, e) in got if (e - t0) / 1e6 > k * T + D + 1e-9) + (K - len(got))
        per[n] = dict(declared=K, delivered=len(got), misses=miss)
    return dict(A_ms=(max(a_end) - t_min) / 1e6 if a_end else None, periodic=per)


def counts(table):
    c = collections.Counter()
    if not os.path.exists(table):
        return c
    nodes = [l.split()[1] for l in open(table) if l.startswith("node ")]
    for l in open(table):
        w = l.split()
        if w and w[0] == "e":
            c[nodes[int(w[2])]] = max(c[nodes[int(w[2])]], int(w[3]) + 1)
    return c


def boot(a, b):
    return an.boot(a, b)


def main():
    rows = []
    for fam in FAMS:
        D = f"{A}/results_a12/{fam}"
        if not os.path.isdir(D):
            continue
        spec = json.load(open(f"{A}/specs/{fam}.json"))
        arms = {}
        c9, c10 = counts(f"{A}/walker/{fam}.table"), counts(f"{A}/a10x/cells/{fam}/table.txt")
        for arm, pat in (("x9", "x9_r*.1.csv"), ("x10", "x10_r*.1.csv"), ("rd", "rd_r*.csv"), ("rt", "rt_r*.csv"),
                         ("r7", "r7_r*.csv")):
            M = {}
            for f in sorted(glob.glob(f"{D}/{pat}")):
                if not re.match(r".*_r\d+(\.1)?\.csv$", f):      # skip S2 per-node traces (rt_r1.loco.csv)
                    continue
                i = re.search(r"_r(\d+)\.", f).group(1)
                m = walker_run(f, spec, c9 if arm == "x9" else c10) if arm.startswith("x") else an.ros_run(f, spec)
                if m and m["A_ms"] is not None:
                    M[i] = m
            arms[arm] = M
        row = dict(platform="ventuno_q", family=fam, session="A12 paired (5 arms x 5 runs, order rotated per round)")
        med = {a: (float(np.median([m["A_ms"] for m in M.values()])) if M else None) for a, M in arms.items()}
        for a, M in arms.items():
            row[f"A_{a}_ms"] = f"{med[a]:.3f}" if med[a] is not None else ""
            row[f"n_{a}"] = len(M)
            row[f"miss_{a}"] = sum(v["misses"] for m in M.values() for v in m["periodic"].values()) if M else ""
            row[f"periodic_{a}"] = sum(v["declared"] for m in M.values() for v in m["periodic"].values()) if M else ""
        for num, den in (("rd", "x9"), ("rt", "x9"), ("r7", "x10"), ("r7", "x9"), ("x10", "x9")):
            if arms[num] and arms[den]:
                an_, ad = [m["A_ms"] for m in arms[num].values()], [m["A_ms"] for m in arms[den].values()]
                lo, hi = boot(an_, ad)
                row[f"ratio_{num}_{den}"] = f"{np.median(an_) / np.median(ad):.4f}"
                row[f"ci_{num}_{den}"] = f"[{lo:.3f}, {hi:.3f}]"
        json.dump(arms, open(f"{D}/metrics.json", "w"), indent=1)
        rows.append(row)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (not k in ("platform", "family", "session"), k))
    with open(f"{A}/results/cells_a12_paired.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    for num, den in (("rd", "x9"), ("rt", "x9"), ("r7", "x10"), ("r7", "x9"), ("x10", "x9")):
        r = [float(x[f"ratio_{num}_{den}"]) for x in rows if x.get(f"ratio_{num}_{den}") and x["family"] != "legged_nav"]
        if r:
            print(f"{num}/{den}: {len(r)} cells geomean {math.exp(sum(map(math.log, r)) / len(r)):.3f}")
    for x in rows:
        print(x["family"], {k: x[k] for k in x if k.startswith("ratio") or k.startswith("miss")})


if __name__ == "__main__":
    main()
