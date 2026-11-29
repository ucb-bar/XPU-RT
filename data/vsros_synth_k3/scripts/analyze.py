#!/usr/bin/env python3
"""analyze.py: per-run metrics (results/runs.csv), per-cell ratio with bootstrap CI (results/cells.csv), numerics
(results/numerics.csv). Metric A = max(end over the aperiodic node's dispatches) - min(start over all dispatches)
of the run (XPU-RT: the measured epoch; ROS 2: all processes, CLOCK_MONOTONIC). Periodic misses: end > nominal
release + D (ROS 2: release k = T0 + k P; XPU-RT: epoch start + k P, mm_tools analyze)."""
import csv, glob, json, os, random, statistics, sys
import numpy as np
K = "/scratch2/dima/vsros_sweep/k3_synth"
sys.path.insert(0, f"{K}/modelblaster/harness_k3ir")
import mm_tools
MODE = sys.argv[1] if len(sys.argv) > 1 else "declared"
PFX, TPRE, SUF = {"declared": ("r_", "", ""), "cpsat": ("c_", "cpsat_", "_cpsat"),
                  "default": ("d_", "cpsat_", "_cpsat_default_ros"), "tuned": ("t_", "cpsat_", "_cpsat_tuned_ros")}[MODE]
FAMS = {"legged_nav": "clipseg", "legged_vla": "smolvla"}
MODEL = {"loco": "loco", "viplanner": "vipl", "da2_depth_2hz": "da2", "clipseg": "clip", "smolvla": "svla"}
P = json.load(open(f"{K}/results/placement.json"))
REF = f"{K}/work/board/ref"


def f32(p):
    return np.fromfile(p, dtype=np.float32)


def numerics(out, node, kind):
    a = f32(out)
    rows = []
    for k in "XA":
        r = f32(f"{REF}/{node}.{k}.out")[: a.size]
        if r.size != a.size:
            rows.append((k, None, None)); continue
        rows.append((k, bool(np.array_equal(a.view(np.uint32), r.view(np.uint32))),
                     float(np.max(np.abs(a - r)) / max(1e-30, float(np.max(np.abs(r)))))))
    return rows


def run_ros(d, fam, aper):
    t = []
    nodes = {}
    for f in glob.glob(f"{d}/*.csv"):
        rows = list(csv.DictReader(open(f)))
        n = os.path.basename(f)[:-4]
        nodes[n] = rows
    S = json.load(open(f"{K}/specs/{fam}.json"))["networks"]
    st = min(int(r["start_ns"]) for rows in nodes.values() for r in rows if int(r["end_ns"]))
    en = max(int(r["end_ns"]) for r in nodes[aper])
    res = {"A_ms": (en - st) / 1e6, "nodes": {}}
    for n, rows in nodes.items():
        if n == aper:
            continue
        D = S[n]["window_duration"] * 1e6
        ran = [r for r in rows if int(r["end_ns"])]
        late = sum(1 for r in ran if int(r["end_ns"]) - int(r["release_ns"]) > D)
        res["nodes"][n] = {"jobs": S[n]["num_instances"], "delivered": len(ran), "late": late,
                           "dropped": S[n]["num_instances"] - len(ran)}
    slack = []
    for f in [f"{d}/{n}.log" for n in S]:
        for l in open(f):
            if l.startswith("RESULT ros2"):
                slack.append(float(l.split("ready_slack_ms=")[1].split()[0]))
    res["min_ready_slack_ms"] = min(slack) if slack else None
    res["valid"] = bool(slack) and min(slack) > 0 and len(slack) == len(S)
    res["num"] = {}
    for n in S:
        o = f"{d}/{n}.out"
        if os.path.exists(o):
            res["num"][n] = numerics(o, n, P[fam]["blocks"][n]["kind"])
    return res


def run_x(d, fam, aper, name):
    tr = f"{d}/{name}.0.csv"
    rows = [r for r in csv.DictReader(open(tr)) if r["epoch"] == "1"]
    st = min(int(r["start_ns"]) for r in rows)
    en = max(int(r["end_ns"]) for r in rows if r["node"] == aper)
    an = mm_tools.analyze(tr, f"{K}/board/up/tabs/x_{TPRE}{fam}.txt")
    res = {"A_ms": (en - st) / 1e6, "nodes": {}, "valid": all(r["status"] == "0" for r in rows)}
    for n, v in an["nodes"].items():
        if n == aper:
            continue
        res["nodes"][n] = {"jobs": v["jobs"], "delivered": v["completed"], "late": v["late"],
                           "dropped": v["dropped"] + v["stopped"]}
    res["num"] = {}
    S = json.load(open(f"{K}/specs/{fam}.json"))["networks"]
    for n in S:
        o = f"{d}/{name}.{MODEL[n]}.out"
        if os.path.exists(o):
            res["num"][n] = numerics(o, n, None)
    return res


def boot(r, x, B=10000, seed=1):
    rng = random.Random(seed)
    v = []
    for _ in range(B):
        a = [rng.choice(r) for _ in r]
        b = [rng.choice(x) for _ in x]
        v.append(statistics.median(a) / statistics.median(b))
    v.sort()
    return v[int(0.025 * B)], v[int(0.975 * B) - 1]


def main():
    runs = []
    num = []
    for d in sorted(glob.glob(f"{K}/work/board/{PFX}*")):
        name = os.path.basename(d)
        if name.endswith("_lost") or not os.path.exists(f"{d}/DONE"):
            continue
        fam = "legged_nav" if "legged_nav" in name else "legged_vla"
        arm = "ros" if "_ros_" in name else "xpurt"
        aper = FAMS[fam]
        r = run_ros(d, fam, aper) if arm == "ros" else run_x(d, fam, aper, name)
        row = {"run": name, "family": fam, "arm": arm, "block": name.rsplit("_", 1)[1], "A_ms": round(r["A_ms"], 3),
               "valid": r["valid"]}
        for n, v in r["nodes"].items():
            row[f"{n}_late"] = v["late"]; row[f"{n}_dropped"] = v["dropped"]; row[f"{n}_jobs"] = v["jobs"]
        runs.append(row)
        for n, L in r["num"].items():
            for k, eq, rel in L:
                num.append({"run": name, "node": n, "ref_kind": k, "byte_equal": eq,
                            "max_abs_err_over_max_abs_ref": None if rel is None else round(rel, 6)})
    keys = []
    for r in runs:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(f"{K}/results/runs{SUF}.csv", "w") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); [w.writerow(r) for r in runs]
    with open(f"{K}/results/numerics{SUF}.csv", "w") as f:
        w = csv.DictWriter(f, ["run", "node", "ref_kind", "byte_equal", "max_abs_err_over_max_abs_ref"])
        w.writeheader(); [w.writerow(r) for r in num]
    cells = []
    for fam in FAMS:
        R = [r["A_ms"] for r in runs if r["family"] == fam and r["arm"] == "ros" and r["valid"]]
        X = [r["A_ms"] for r in runs if r["family"] == fam and r["arm"] == "xpurt" and r["valid"]]
        if not R or not X:
            continue
        lo, hi = boot(R, X)
        mr, mx = statistics.median(R), statistics.median(X)
        def miss(arm):
            s = []
            for n in [k[:-5] for k in runs[0] if k.endswith("_late")] + []:
                pass
            tot = {}
            for r in runs:
                if r["family"] != fam or r["arm"] != arm or not r["valid"]:
                    continue
                for k, v in r.items():
                    if k.endswith("_late") or k.endswith("_dropped") or k.endswith("_jobs"):
                        tot[k] = tot.get(k, 0) + v
            nodes = sorted({k.rsplit("_", 1)[0] for k in tot})
            return ";".join(f"{n} late {tot[n + '_late']}/{tot[n + '_jobs']} drop {tot[n + '_dropped']}" for n in nodes)
        bl = P[fam]["blocks"]
        place = ";".join(f"{n}={b['kind']}{b['cpus'][0]}-{b['cpus'][-1]}" for n, b in bl.items())
        if MODE == "tuned":
            T = json.load(open(f"{K}/results/placement_tuned.json"))[fam]
            place = "A6 tuned: " + ";".join(f"{n}={b['kind']}{b['cpus'][0]}-{b['cpus'][-1]}" for n, b in T.items())
        if MODE == "default":
            place = "none (A5 default ROS 2: no affinity, k3ir default one unplaced worker, x100 kernels; observed Cpus_allowed 0-7)"
        arm2 = "XPU-RT k3ir mm walker FIFO20 shed0 iso profiles (k3_mmkopt kernels), solve " + (
            "--solver auto (declared arm)" if MODE == "declared" else ("--solver cpsat 120 s warm best (Amendment A3 primary arm XPU-RT (CP-SAT warm-best); fresh paired ROS 2 runs)" if MODE == "cpsat"
             else "--solver cpsat 120 s warm best (primary XPU-RT arm, fresh runs) vs " + (
                 "A5 default ROS 2 (primary ROS 2 arm)" if MODE == "default" else "A6 tuned ROS 2")))
        note = (f"H={P[fam]['H_ms']}ms aperiodic={FAMS[fam]}; periodic late/jobs summed over the valid runs: XPU-RT [{miss('xpurt')}] ROS2 "
                f"[{miss('ros')}]; ROS2 blocks {place}; no data edges (independent tasks); {arm2}")
        cells.append({"platform": "K3", "family": fam, "config": "full", "ratio": round(mr / mx, 4), "ci_lo": round(lo, 4),
                      "ci_hi": round(hi, 4), "a_ros_med": round(mr, 3), "a_xpurt_med": round(mx, 3), "n_ros": len(R),
                      "n_xpurt": len(X), "note": note})
    with open(f"{K}/results/cells{SUF}.csv", "w") as f:
        w = csv.DictWriter(f, ["platform", "family", "config", "ratio", "ci_lo", "ci_hi", "a_ros_med", "a_xpurt_med",
                               "n_ros", "n_xpurt", "note"])
        w.writeheader(); [w.writerow(c) for c in cells]
    for c in cells:
        print(c)


if __name__ == "__main__":
    main()
