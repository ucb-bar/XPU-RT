#!/usr/bin/env python3
"""A9 VENTUNO: per-run metric A and misses, cell ratios (median A(ROS 2) / median A(XPU-RT), percentile bootstrap 10 000,
seed 1) for the default (A5) and tuned (A6) ROS 2 arms against their paired fresh XPU-RT runs, and the CSVs.

XPU-RT runs: k3mm walker trace <run>.0.csv (epoch 0 = warm-up, epoch 1 measured; origin = t0 + hyper; a periodic
instance misses if end > origin + rel + window or its entry was shed / skipped). ROS 2 runs: harness trace CSV (ns from
the common t0); misses on the k*T grid (and the v2 timer-phase grid, as the sweep's analyze.py).

  analyze_a9.py            -> results/<fam>/metrics_{default,tuned}.json, results/cells_cpsat_{default,tuned}_ros.csv
"""
import collections, csv, glob, json, math, os, re
import numpy as np

A = "/scratch2/dima/vsros_sweep/a9_ventuno"
OLD = "/scratch2/dima/vsros_sweep/ventuno/results"
FAMS = ["3net", "control_mix", "depth_contended", "perception_heavy", "saturation", "scale_ladder", "tight_loop_hot",
        "legged_nav", "bimodal"]


def xpurt_run(path, spec, table_ents):
    rows = list(csv.DictReader(open(path)))
    H = spec["hyperperiod_ms"] * 1e6
    nets = spec["networks"]
    ep = [r for r in rows if r["epoch"] == "1"]
    if not ep:
        return None
    t0 = int(ep[0]["t0_ns"]) + H
    aper = [n for n, v in nets.items() if not v.get("period")]
    run = [r for r in ep if r["status"] == "0"]
    t_min = min(int(r["start_ns"]) for r in run)
    a_end = [int(r["end_ns"]) for r in run if r["node"] in aper]
    sched = collections.Counter()
    for e in table_ents:
        sched[e[0]] = max(sched[e[0]], e[1] + 1)
    inst = {}
    for r in ep:
        k = (r["node"], int(r["inst"]))
        ok = r["status"] == "0"
        e = int(r["end_ns"])
        p = inst.get(k, [True, 0])
        inst[k] = [p[0] and ok, max(p[1], e)]
    per = {}
    for n, v in nets.items():
        if not v.get("period"):
            continue
        T, D, K0 = v["period"], v.get("window_duration", v["period"]), v["num_instances"]
        K = min(K0, sched[n])
        got = [(k, inst[(n, k)]) for k in range(K) if (n, k) in inst and inst[(n, k)][0]]
        miss = sum(1 for k, (ok, e) in got if (e - t0) / 1e6 > k * T + D + 1e-9) + (K - len(got))
        per[n] = dict(declared=K, delivered=len(got), misses=miss, spec_instances=K0, pruned=K0 - K)
    return dict(A_ms=(max(a_end) - t_min) / 1e6 if a_end else None, periodic=per,
                dropped=sum(1 for r in ep if r["status"] in ("1", "2")))


def ros_run(path, spec):
    if not os.path.exists(path):
        return None
    ent = []
    for l in open(path).read().strip().split("\n")[1:]:
        n, k, d, h, rel, s, e = l.split(",")
        ent.append((n, int(k), int(s), int(e)))
    if not ent:
        return None
    nets = spec["networks"]
    aper = [n for n, v in nets.items() if not v.get("period")]
    t_min = min(s for _, _, s, _ in ent)
    a_end = [e for n, _, _, e in ent if n in aper]
    inst = {(n, k): (s, e) for n, k, s, e in ent}
    per = {}
    for n, v in nets.items():
        if not v.get("period"):
            continue
        T, D, K = v["period"], v.get("window_duration", v["period"]), v["num_instances"]
        got = [(k, inst[(n, k)]) for k in range(K) if (n, k) in inst]
        miss = sum(1 for k, (s, e) in got if e / 1e6 > k * T + D + 1e-9) + (K - len(got))
        per[n] = dict(declared=K, delivered=len(got), misses=miss)
        if (n, 0) in inst:
            off = inst[(n, 0)][1] / 1e6
            per[n]["misses_timer_grid"] = sum(1 for k, (s, e) in got if k >= 1 and e / 1e6 > off + k * T + D + 1e-9) \
                + (1 if inst[(n, 0)][1] / 1e6 > D else 0) + (K - len(got))
    return dict(A_ms=(max(a_end) - t_min) / 1e6 if a_end else None, periodic=per)


def boot(a, b, n=10000, seed=1):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    r = [np.median(rng.choice(a, len(a))) / np.median(rng.choice(b, len(b))) for _ in range(n)]
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def table_ents(fam):
    p = f"{A}/walker/{fam}.table"
    out = []
    if not os.path.exists(p):
        return out
    for l in open(p):
        w = l.split()
        if w and w[0] == "e":
            out.append((None, int(w[3]), int(w[2])))
    nodes = [l.split()[1] for l in open(p) if l.startswith("node ")]
    return [(nodes[node], inst) for _, inst, node in out]


def old_ratio(fam, arm):
    f = {"default": "cells_cpsat_default_ros.csv", "tuned": "cells_cpsat_tuned_ros.csv", "a7": "cells_cpsat_existing_rt.csv"}[arm]
    p = f"{OLD}/{f}"
    if not os.path.exists(p):
        return None
    for r in csv.DictReader(open(p)):
        if r["family"] == fam and r["ratio"]:
            return float(r["ratio"])
    return None


def solve_status(fam):
    p = f"{A}/solve/{fam}/solve.log"
    if not os.path.exists(p):
        return ""
    t = open(p, errors="replace").read()
    if "FALLBACK to the hint" in t:
        return "fallback"
    m = re.findall(r"cpsat status=(\w+)", t)
    return m[-1] if m else "unknown"


def placement_xpurt(fam):
    """kinds used per network in the schedule (from the table): e.g. yolov8_nano=H x1, dronet=B x4 ..."""
    p = f"{A}/walker/{fam}.table"
    if not os.path.exists(p):
        return ""
    nodes = [l.split()[1] for l in open(p) if l.startswith("node ")]
    use = collections.defaultdict(collections.Counter)
    for l in open(p):
        w = l.split()
        if w and w[0] == "e":
            ncpu = int(w[14])
            cpus = [int(x) for x in w[15:15 + ncpu]]
            k = "H" if cpus[0] >= 16 and cpus[0] != 18 else "G" if cpus[0] == 18 else ("L" if cpus[0] >= 4 else "B")
            use[nodes[int(w[2])]][f"{k}{ncpu}"] += 1
    return " ".join(f"{n}=" + "+".join(f"{k}:{c}" for k, c in v.most_common()) for n, v in use.items())


def main():
    out = {"default": [], "tuned": []}
    for fam in FAMS:
        sp = f"{A}/specs/{fam}.json"
        if not os.path.exists(sp):
            continue
        spec = json.load(open(sp))
        te = table_ents(fam)
        for arm, rp in (("default", "rosd"), ("tuned", "rost")):
            D = f"{A}/results/{fam}"
            X, R = {}, {}
            for f in sorted(glob.glob(f"{D}/{arm}_xpurt_r*.0.csv")):
                i = re.search(r"_r(\d+)\.0\.csv", f).group(1)
                m = xpurt_run(f, spec, te)
                if m and m["A_ms"] is not None:
                    X[i] = m
            for f in sorted(glob.glob(f"{D}/{arm}_{rp}_r*.csv")):
                i = re.search(r"_r(\d+)\.csv", f).group(1)
                m = ros_run(f, spec)
                if m and m["A_ms"] is not None:
                    R[i] = m
            row = dict(platform="ventuno_q", family=fam, config=f"A9 own stack (XPU-RT CP-SAT vs {arm} ROS 2)",
                       solve_status=solve_status(fam), n_xpurt=len(X), n_ros=len(R))
            if X and R:
                ax = [m["A_ms"] for m in X.values()]
                ar = [m["A_ms"] for m in R.values()]
                ratio = float(np.median(ar) / np.median(ax))
                lo, hi = boot(ar, ax)
                tot = lambda M, key: sum(v[key] for m in M.values() for v in m["periodic"].values())
                row.update(ratio=f"{ratio:.4f}", ci_lo=f"{lo:.4f}", ci_hi=f"{hi:.4f}", a_ros_med=f"{np.median(ar):.3f}",
                           a_xpurt_med=f"{np.median(ax):.3f}", xpurt_miss=tot(X, "misses"), xpurt_periodic=tot(X, "declared"),
                           xpurt_delivered=tot(X, "delivered"), ros_miss=tot(R, "misses"), ros_periodic=tot(R, "declared"),
                           ros_delivered=tot(R, "delivered"),
                           ros_miss_timer_grid=sum(v.get("misses_timer_grid", 0) for m in R.values() for v in m["periodic"].values()),
                           xpurt_dropped=sum(m["dropped"] for m in X.values()),
                           old_ratio=old_ratio(fam, arm), old_a7_ratio=old_ratio(fam, "a7"))
                json.dump(dict(xpurt=X, ros=R, ratio=ratio, ci=[lo, hi]), open(f"{D}/metrics_{arm}.json", "w"), indent=1)
            row["xpurt_placement"] = placement_xpurt(fam)
            if arm == "tuned" and os.path.exists(f"{A}/specs/{fam}.tuned_place.json"):
                pl = json.load(open(f"{A}/specs/{fam}.tuned_place.json"))["place"]
                row["ros_placement"] = " ".join(
                    f"{n}={v['backend']}" + (f":{v['kind']}{v['cores'][0]}-{v['cores'][-1]}x{v['width']}" if v["backend"] == "neon" else "")
                    for n, v in pl.items())
            elif arm == "default":
                row["ros_placement"] = "every node neon, 1 unpinned worker (library default)"
            out[arm].append(row)
    cols = ["platform", "family", "config", "solve_status", "ratio", "ci_lo", "ci_hi", "a_ros_med", "a_xpurt_med", "n_ros",
            "n_xpurt", "xpurt_miss", "xpurt_periodic", "ros_miss", "ros_periodic", "xpurt_delivered", "ros_delivered",
            "ros_miss_timer_grid", "xpurt_dropped", "old_ratio", "old_a7_ratio", "xpurt_placement", "ros_placement"]
    for arm, rows in out.items():
        with open(f"{A}/results/cells_cpsat_{arm}_ros.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        rat = [float(r["ratio"]) for r in rows if r.get("ratio")]
        if rat:
            print(f"[{arm}] {len(rat)} cells geomean {math.exp(sum(map(math.log, rat)) / len(rat)):.3f}")
        for r in rows:
            print(arm, r["family"], r.get("ratio"), r.get("old_ratio"), r.get("xpurt_miss"), r.get("ros_miss"))


if __name__ == "__main__":
    main()
