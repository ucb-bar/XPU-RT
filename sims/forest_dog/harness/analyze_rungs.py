"""Tables for the perception-rung closed-loop check (arms/rungs.json): success per rung with trail-cluster bootstrap CIs,
paired differences against the reference rung, outcome categories, progress, time and path deviation.

Primary: success pooled over people off / on and reps (all episodes of a trail form one cluster); paired difference
rung - REF of the per-trail success means, 10 000 trail-cluster bootstrap resamples, 95 % CI (99 % = Bonferroni over
the five rung comparisons, secondary). Secondary: the same per people setting, outcomes, mean progress, median time
of successful episodes and the paired time difference on episodes both arms complete, mean cross-track error.
  python analyze_rungs.py --vp DIR [DIR ...] [--trails 31000-31063] [--ref R0] --out rungs.md [--json rungs.json]
"""
import argparse, collections, glob, json, os, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--vp", nargs="+", required=True)
ap.add_argument("--trails", default="31000-31063")
ap.add_argument("--ref", default="R0")
ap.add_argument("--order", default="R0,R0z,R1,R2,R3,R5,G1")
ap.add_argument("--out", required=True)
ap.add_argument("--json", default=None)
ap.add_argument("--B", type=int, default=10000)
a = ap.parse_args()
t0, t1 = (int(v) for v in a.trails.split("-"))
E = collections.defaultdict(dict)       # arm -> {(trail, people, rep): rec}
for d in a.vp:
    for f in glob.glob(os.path.join(d, "**", "vp_*_p[01].jsonl"), recursive=True):
        pp = int(re.search(r"_p([01])\.jsonl$", f).group(1))
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                if t0 <= int(r["trail_seed"]) <= t1:
                    E[r["arm"]][(int(r["trail_seed"]), pp, int(r["rep"]))] = r
ORD = [x for x in a.order.split(",") if x in E] + sorted(set(E) - set(a.order.split(",")))
rng = np.random.default_rng(12345)
OUTC = ("success", "obstacle", "person", "off_trail", "timeout", "fall")


def sel(arm, pp):
    return {k: v for k, v in E[arm].items() if pp is None or k[1] == pp}


def by_trail(recs, fn):
    o = collections.defaultdict(list)
    for (s, _, _), r in recs.items():
        v = fn(r)
        if v is not None:
            o[s].append(v)
    return {s: float(np.mean(v)) for s, v in o.items()}


def boot(vals, q=(2.5, 97.5)):
    v = np.array(list(vals.values()))
    if not len(v):
        return float("nan"), [float("nan")] * len(q)
    m = v[rng.integers(0, len(v), (a.B, len(v)))].mean(1)
    return float(v.mean()), [float(x) for x in np.percentile(m, q)]


def paired(A, B, pp, fn):
    ra, rb = sel(A, pp), sel(B, pp)
    com = sorted(set(ra) & set(rb))
    da = by_trail({k: ra[k] for k in com}, fn); db = by_trail({k: rb[k] for k in com}, fn)
    ts = sorted(set(da) & set(db))
    return {s: da[s] - db[s] for s in ts}, len(com)


SUC = lambda r: float(r["outcome"] == "success")
L = [f"# Perception rungs in the closed loop (forest_ground_v2 trails {t0}-{t1}, V 0.8 m/s, YOLO safety layer on)\n",
     "Success with 95 % trail-cluster bootstrap CIs (10 000 resamples over trails; every episode of a trail in one cluster).\n"]
J = {}
for pp, lab in ((None, "people off and on (primary)"), (0, "people off"), (1, "people on")):
    L.append(f"\n## {lab}\n")
    L.append(f"| arm | n | trails | success [95 % CI] | {a.ref} diff [95 % CI] | [99 % CI] | success | obstacle | person | off-trail | timeout | fall | other | mean progress | median t success (s) | t diff on both-success (s) [95 % CI] | xte mean (m) |")
    L.append("|" + "---|" * 17)
    for arm in ORD:
        R = sel(arm, pp)
        if not R:
            continue
        m, ci = boot(by_trail(R, SUC))
        oc = collections.Counter(r["outcome"] for r in R.values())
        other = {k: v for k, v in oc.items() if k not in OUTC}
        ts = [r["t"] for r in R.values() if r["outcome"] == "success"]
        prog = np.mean([r["progress"] for r in R.values()]); xte = np.mean([r.get("xte_mean", np.nan) for r in R.values()])
        dcell = d99 = tcell = "-"
        key = f"{arm}_{'all' if pp is None else 'p%d' % pp}"
        J[key] = dict(n=len(R), success=m, ci95=ci, outcomes=dict(oc), progress=float(prog), xte=float(xte),
                      t_success_median=float(np.median(ts)) if ts else None)
        if arm != a.ref and a.ref in E:
            dd, nc = paired(arm, a.ref, pp, SUC)
            dm, (lo, hi, lo99, hi99) = boot(dd, (2.5, 97.5, 0.5, 99.5))
            dcell = f"{dm:+.3f} [{lo:+.3f}, {hi:+.3f}] ({len(dd)} tr)"; d99 = f"[{lo99:+.3f}, {hi99:+.3f}]"
            ra, rb = sel(arm, pp), sel(a.ref, pp)
            both = {k: (ra[k]["t"] - rb[k]["t"]) for k in set(ra) & set(rb) if ra[k]["outcome"] == "success" and rb[k]["outcome"] == "success"}
            tdt = by_trail({k: dict(v=v) for k, v in both.items()}, lambda r: r["v"])
            tm, (tlo, thi) = boot(tdt)
            tcell = f"{tm:+.1f} [{tlo:+.1f}, {thi:+.1f}] ({len(both)} ep)"
            J[key].update(diff=dm, diff_ci95=[lo, hi], diff_ci99=[lo99, hi99], diff_trails=len(dd), t_diff=tm, t_diff_ci95=[tlo, thi])
        L.append(f"| {arm} | {len(R)} | {len({k[0] for k in R})} | {m:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {dcell} | {d99} | "
                 + " | ".join(str(oc[k]) for k in OUTC) + f" | {other if other else ''} | {prog:.3f} | "
                 f"{np.median(ts) if ts else float('nan'):.1f} | {tcell} | {xte:.3f} |")
# discordant pairs vs REF (episode level)
L.append(f"\n## Episode-level discordance against {a.ref} (all episodes)\n")
L.append(f"| arm | common episodes | both succeed | only {a.ref} succeeds | only the arm succeeds | both fail | outcomes where only {a.ref} succeeds |")
L.append("|---|---|---|---|---|---|---|")
for arm in ORD:
    if arm == a.ref or a.ref not in E:
        continue
    ra, rb = E[arm], E[a.ref]; com = sorted(set(ra) & set(rb))
    c = collections.Counter((ra[k]["outcome"] == "success", rb[k]["outcome"] == "success") for k in com)
    lost = collections.Counter(ra[k]["outcome"] for k in com if rb[k]["outcome"] == "success" and ra[k]["outcome"] != "success")
    L.append(f"| {arm} | {len(com)} | {c[(True, True)]} | {c[(False, True)]} | {c[(True, False)]} | {c[(False, False)]} | {dict(lost) if lost else ''} |")
# loop diagnostics
L.append("\n## Loop diagnostics (all episodes)\n")
L.append("| arm | plans | modelled plan delay ms | mean fear | fear > 0.5 | GPU ms seg | GPU ms DA-V2 | GPU ms ViPlanner | halt s / episode | slow s / episode | min person range median (m) |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|")
for arm in ORD:
    V_ = [r["vip"] for r in E[arm].values() if r.get("vip")]
    if not V_:
        continue
    n = sum(v["n"] for v in V_); fe = [p_[2] for v in V_ for p_ in v["plan"]]
    ms = {k: sum(v["ms"][k] for v in V_) / max(1, n) for k in ("seg", "dep", "vip")}
    S_ = [v["safety"] for v in V_ if v.get("safety")]
    mr = [x["min_r"] for x in S_ if x.get("min_r") is not None]
    L.append(f"| {arm} | {n} | {V_[0]['spec'].get('npu_ms', 0)} | {np.mean(fe):.3f} | {np.mean(np.array(fe) > 0.5):.3f} | {ms['seg']:.1f} | {ms['dep']:.1f} | {ms['vip']:.1f} | "
             + (f"{np.mean([x['halt_s'] for x in S_]):.1f} | {np.mean([x['slow_s'] for x in S_]):.1f} | {np.median(mr) if mr else float('nan'):.2f} |" if S_ else "- | - | - |"))
L.append("\n## Failures (trail:people:rep outcome hit, progress)\n")
for arm in ORD:
    f = [f"{s}:p{p}:{r} {x['outcome']}{(' ' + str(x.get('hit_kind'))) if x.get('hit_kind') else ''} ({x['progress']:.2f})"
         for (s, p, r), x in sorted(E[arm].items()) if x["outcome"] != "success"]
    if f:
        L.append(f"- {arm} ({len(f)}): " + "; ".join(f))
open(a.out, "w").write("\n".join(L) + "\n")
if a.json:
    json.dump(J, open(a.json, "w"), indent=1)
print("\n".join(L))
