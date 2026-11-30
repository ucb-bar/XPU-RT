"""Held-out tables (PREDECLARE section 5): per arm x people setting success with a trail-cluster bootstrap CI, outcomes,
progress; paired attribution differences; obstacle kinds. Records: this study's vp_<seed>_p<0|1>.jsonl, Stage 3b
fg_<seed>_p<0|1>.jsonl (diffloco_steer rb-ds-1 test_fg), forest_ground kinsim runs/kin/lat_v0.8_p<0|1>/<seed>.jsonl.
  python analyze.py --vp DIR [--s3b DIR] [--kin DIR] [--trails 31000-31063] --out results/heldout.md
"""
import argparse, collections, glob, json, os, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--vp", nargs="+", required=True)
ap.add_argument("--s3b", default="", help="optional: diffloco_steer Stage 3b fg_*.jsonl dir (P* + student reference)")
ap.add_argument("--kin", default="", help="optional: forest_ground kinsim runs/kin dir")
ap.add_argument("--trails", default="31000-31063")
ap.add_argument("--out", required=True)
ap.add_argument("--B", type=int, default=10000)
ap.add_argument("--json", default=None)
a = ap.parse_args()
t0, t1 = (int(v) for v in a.trails.split("-"))
TR = list(range(t0, t1 + 1))
R = collections.defaultdict(dict)       # (arm, people) -> {(trail, rep): rec}


def add(rec, people, src):
    s = int(rec["trail_seed"])
    if s < t0 or s > t1:
        return
    R[(rec["arm"], people)][(s, int(rec["rep"]))] = dict(rec, _src=src)


for d in a.vp:
    for f in glob.glob(os.path.join(d, "**", "vp_*_p[01].jsonl"), recursive=True):
        pp = int(re.search(r"_p([01])\.jsonl$", f).group(1))
        for l in open(f):
            if l.strip():
                add(json.loads(l), pp, "vp")
if a.s3b and os.path.isdir(a.s3b):
    for f in glob.glob(os.path.join(a.s3b, "fg_*_p[01].jsonl")):
        pp = int(re.search(r"_p([01])\.jsonl$", f).group(1))
        for l in open(f):
            if l.strip():
                add(json.loads(l), pp, "s3b")
if a.kin and os.path.isdir(a.kin):
    for pp in (0, 1):
        for f in glob.glob(os.path.join(a.kin, f"lat_v0.8_p{pp}", "*.jsonl")):
            for l in open(f):
                if l.strip():
                    r = json.loads(l); r["arm"] = "kin_pgt_lat"; add(r, pp, "kinsim")

ORDER = ["kin_pgt_lat", "tea_pgt_lat", "dlm_pgt_lat", "vip_gt_kin", "vip_gt_tea", "vip_gt_stu", "vipA_kin", "vipA_stu",
         "vipC_kin", "vipC_stu", "vipCY_stu"]
arms = [x for x in ORDER if any(k[0] == x for k in R)] + sorted({k[0] for k in R} - set(ORDER))
rng = np.random.default_rng(12345)


def per_trail(arm, pp, key="success"):
    d = R.get((arm, pp), {})
    out = {}
    for (s, r), rec in d.items():
        out.setdefault(s, []).append(float(rec[key]) if key != "success" else float(rec["outcome"] == "success"))
    return {s: np.mean(v) for s, v in out.items()}, {s: len(v) for s, v in out.items()}


def boot(vals_by_trail, trails, B=a.B):
    v = np.array([vals_by_trail[s] for s in trails])
    if not len(v):
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(v), (B, len(v)))
    m = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def kind_of(hk):
    if not hk:
        return "?"
    k = str(hk).split(":")[0]
    if k == "undergrowth":
        aid = str(hk).split(":")[1]
        return "sapling" if "sapling" in aid else k
    return k


lines = ["# ViPlanner chain results (forest_ground_v2 test trails %d-%d, reps 0-1, V 0.8 m/s)\n" % (t0, t1)]
lines.append("Success with 95 % trail-cluster bootstrap CI (trail means, 10 000 resamples). Obstacle kinds from the trunk-box hit id.\n")
J = {}
for pp in (0, 1):
    lines.append(f"\n## People {'on' if pp else 'off'}\n")
    lines.append("| arm | n | trails | success [95 % CI] | obstacle | person | off-trail | timeout | fall | mean progress | obstacle kinds | median t success (s) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        d = R.get((arm, pp), {})
        if not d:
            continue
        pt, cnt = per_trail(arm, pp)
        trs = sorted(pt)
        m, lo, hi = boot(pt, trs)
        oc = collections.Counter(rec["outcome"] for rec in d.values())
        ok = collections.Counter(kind_of(rec.get("hit_kind")) for rec in d.values() if rec["outcome"] == "obstacle")
        prog = np.mean([rec["progress"] for rec in d.values()])
        ts = [rec["t"] for rec in d.values() if rec["outcome"] == "success"]
        other = {k: v for k, v in oc.items() if k not in ("success", "obstacle", "person", "off_trail", "timeout", "fall")}
        lines.append(f"| {arm} | {len(d)} | {len(trs)} | {m:.3f} [{lo:.3f}, {hi:.3f}] | {oc['obstacle']} | {oc['person']} | {oc['off_trail']} | "
                     f"{oc['timeout']} | {oc['fall']}{(' ' + str(other)) if other else ''} | {prog:.3f} | {dict(ok) if ok else ''} | {np.median(ts) if ts else float('nan'):.1f} |")
        J[f"{arm}_p{pp}"] = dict(n=len(d), trails=len(trs), success=m, ci=[lo, hi], outcomes=dict(oc), obstacle_kinds=dict(ok), progress=float(prog))
PAIRS = [("planner (ViPlanner GT vs P*, kinematic)", "vip_gt_kin", "kin_pgt_lat"),
         ("planner with student legs", "vip_gt_stu", "dlm_pgt_lat"),
         ("legs: student vs kinematic (ViPlanner GT)", "vip_gt_stu", "vip_gt_kin"),
         ("legs: teachers vs kinematic (ViPlanner GT)", "vip_gt_tea", "vip_gt_kin"),
         ("legs: student vs teachers (ViPlanner GT)", "vip_gt_stu", "vip_gt_tea"),
         ("semantics: net vs GT (kinematic)", "vipA_kin", "vip_gt_kin"),
         ("semantics: net vs GT (student)", "vipA_stu", "vip_gt_stu"),
         ("metric depth: DA-V2 vs GT (kinematic)", "vipC_kin", "vipA_kin"),
         ("metric depth: DA-V2 vs GT (student)", "vipC_stu", "vipA_stu"),
         ("track A stack vs P* + student", "vipA_stu", "dlm_pgt_lat"),
         ("track C stack vs P* + student", "vipC_stu", "dlm_pgt_lat"),
         ("YOLO safety layer on the track C stack", "vipCY_stu", "vipC_stu")]
lines.append("\n## Paired differences of success (per-trail means over common trails; trail-cluster bootstrap 95 % CI)\n")
lines.append("| comparison | A - B | people off: diff [95 % CI] (trails) | people on: diff [95 % CI] (trails) |")
lines.append("|---|---|---|---|")
for nm, A, B in PAIRS:
    cells = []
    for pp in (0, 1):
        pa, _ = per_trail(A, pp); pb, _ = per_trail(B, pp)
        com = sorted(set(pa) & set(pb))
        if not com:
            cells.append("-"); continue
        dd = {s: pa[s] - pb[s] for s in com}
        m, lo, hi = boot(dd, com)
        cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] ({len(com)})")
        J[f"diff_{A}_{B}_p{pp}"] = dict(diff=m, ci=[lo, hi], trails=len(com))
    lines.append(f"| {nm} | {A} - {B} | {cells[0]} | {cells[1]} |")
lines.append("\n## People on - off per arm (paired by trail)\n")
lines.append("| arm | on - off [95 % CI] (trails) |")
lines.append("|---|---|")
for arm in arms:
    p0, _ = per_trail(arm, 0); p1, _ = per_trail(arm, 1)
    com = sorted(set(p0) & set(p1))
    if com:
        m, lo, hi = boot({s: p1[s] - p0[s] for s in com}, com)
        lines.append(f"| {arm} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] ({len(com)}) |")
# failures list for the ViPlanner arms
lines.append("\n## Failures of the ViPlanner arms (trail:rep outcome detail)\n")
for pp in (0, 1):
    for arm in arms:
        if not arm.startswith("vip"):
            continue
        d = R.get((arm, pp), {})
        f = [f"{s}:{r} {rec['outcome']}{(' ' + str(rec.get('hit_kind'))) if rec.get('hit_kind') else ''} (prog {rec['progress']:.2f})"
             for (s, r), rec in sorted(d.items()) if rec["outcome"] != "success"]
        if f:
            lines.append(f"- {arm} people {'on' if pp else 'off'} ({len(f)}): " + "; ".join(f))
# planner diagnostics
lines.append("\n## ViPlanner diagnostics (vip arms): mean fear, share of plans with fear > 0.5, in-loop GPU ms per call (L40S, batched over the job's due envs)\n")
lines.append("| arm | people | plans | mean fear | fear > 0.5 | ms ViPlanner | ms segmenter | ms DA-V2 |")
lines.append("|---|---|---|---|---|---|---|---|")
for pp in (0, 1):
    for arm in arms:
        d = R.get((arm, pp), {})
        V_ = [rec.get("vip") for rec in d.values() if rec.get("vip")]
        if not V_:
            continue
        fe = [p_[2] for v in V_ for p_ in v["plan"]]
        n = sum(v["n"] for v in V_)
        ms = {k: sum(v["ms"][k] for v in V_) / max(1, n) for k in ("vip", "seg", "dep")}
        lines.append(f"| {arm} | {pp} | {n} | {np.mean(fe):.3f} | {np.mean(np.array(fe) > 0.5):.3f} | {ms['vip']:.1f} | {ms['seg']:.1f} | {ms['dep']:.1f} |")
# YOLO safety layer (vip_safety.py) diagnostics
lines.append("\n## YOLO safety layer (arms with a safety key)\n")
lines.append("| arm | people | episodes | frames | frames with a person box | frames with a person in the corridor | mean halt s / episode | mean slow s / episode | min range (m) median | ms YOLO |")
lines.append("|---|---|---|---|---|---|---|---|---|---|")
for pp in (0, 1):
    for arm in arms:
        d = R.get((arm, pp), {})
        S_ = [rec["vip"]["safety"] for rec in d.values() if rec.get("vip") and rec["vip"].get("safety")]
        if not S_:
            continue
        fr = sum(x["frames"] for x in S_)
        mr = [x["min_r"] for x in S_ if x["min_r"] is not None]
        lines.append(f"| {arm} | {pp} | {len(S_)} | {fr} | {sum(x['frames_person'] for x in S_)} | {sum(x['frames_corridor'] for x in S_)} | "
                     f"{np.mean([x['halt_s'] for x in S_]):.1f} | {np.mean([x['slow_s'] for x in S_]):.1f} | {np.median(mr) if mr else float('nan'):.2f} | "
                     f"{np.mean([x['ms'] for x in S_]):.1f} |")
open(a.out, "w").write("\n".join(lines) + "\n")
if a.json:
    json.dump(J, open(a.json, "w"), indent=1)
print("\n".join(lines))
