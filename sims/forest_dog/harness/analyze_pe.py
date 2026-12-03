#!/usr/bin/env python3
"""planner-eval stage 1 analysis: closed loop on the forest_dog dynamic-obstacle course (vip_dyn.py), arms of
tools/mk_pe_arms.py, n trails x 2 reps per arm and speed.

  analyze_pe.py OUT_PREFIX RUN.jsonl ... [--layouts DIR] [--ref A0]  -> OUT_PREFIX.md / .json

Per episode (pre-declared in /scratch2/dima/planner_eval/PREDECLARE.md):
  success      harness outcome success, no dynamic agent inside the robot footprint, t <= 1.6 goal / v
  OOB          out of bounds = the trunk centre farther from the main-trail (or spur) centreline than the local half
               width w(s) / 2 (layout geometry, 20 Hz trajectory). oob_s = time out of bounds (s), oob_n = excursions
               (contiguous OOB intervals, gaps < 0.5 s merged, each >= 0.2 s), oob_s_fp = time the footprint
               (half width 0.15 m) crosses the edge, oob_max = max distance past the edge (m)
  collisions   per encounter (fired agent) and kind: pcross / bcross / bstop
  weave        lat_std: std of the centreline offset after removing its 3 s moving mean (m); yaw_weave: amplitude of the
               heading error to the trail tangent in 0.2-1.5 Hz (deg, rms-equivalent); off_mean / off_abs descriptive
  t_goal       time of successful episodes; plan_ms: host ms per plan (planner + post-processing, fp32)
Paired differences against the reference arm (same trail, rep, speed): mean with a 95 % trail-cluster bootstrap.
"""
import argparse, collections, json, math, os, re, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("runs", nargs="+")
ap.add_argument("--layouts", default=os.environ.get("FG_ROOT", "/scratch2/dima/forest_ground") + "/cache/layouts_v2")
ap.add_argument("--ref", default="A0"); ap.add_argument("--ref2", default="A1")
args = ap.parse_args()
LAY = {}


class Bounds:
    def __init__(self, lay):
        from scipy.spatial import cKDTree
        self.parts = []
        for key in ("trail", "spur"):
            t = lay.get(key)
            if not t: continue
            s = np.asarray(t["s"]); ss = np.arange(0, s[-1], 0.02)
            xy = np.stack([np.interp(ss, s, t["x"]), np.interp(ss, s, t["y"])], 1)
            self.parts.append((cKDTree(xy), np.interp(ss, s, t["w"]), xy, ss))

    def excess(self, P):
        P = np.asarray(P)[:, :2]; best = np.full(len(P), np.inf); off = head = None
        for k, (kd, w, xy, ss) in enumerate(self.parts):
            d, j = kd.query(P); best = np.minimum(best, d - w[j] / 2)
            if k == 0:
                j2 = np.clip(j + 1, 0, len(xy) - 1); j1 = np.clip(j2 - 1, 0, len(xy) - 1)
                tg = xy[j2] - xy[j1]; tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
                rel = P - xy[j]; off = tg[:, 0] * rel[:, 1] - tg[:, 1] * rel[:, 0]; head = np.arctan2(tg[:, 1], tg[:, 0])
        return best, off, head


def bounds_for(seed):
    if seed not in LAY:
        sp = "train" if 10000 <= seed < 12000 else "test"
        LAY[seed] = Bounds(json.load(open(os.path.join(args.layouts, f"{sp}_{seed}.json"))))
    return LAY[seed]


def intervals(mask, t, gap=0.5, min_len=0.2):
    iv = []; s = None
    for k in range(len(mask)):
        if mask[k] and s is None: s = t[k]
        if not mask[k] and s is not None: iv.append([s, t[k - 1]]); s = None
    if s is not None: iv.append([s, t[-1]])
    out = []
    for a, b in iv:
        if out and a - out[-1][1] < gap: out[-1][1] = b
        else: out.append([a, b])
    return [x for x in out if x[1] - x[0] >= min_len - 1e-9]


def band(sig, fs, lo, hi):
    s = sig - sig.mean(); f = np.fft.rfftfreq(len(s), 1 / fs); W = np.fft.rfft(s)
    return float(np.sqrt(2 * np.sum(np.abs(W[(f > lo) & (f < hi)]) ** 2)) / len(s))


def episode(d):
    m = re.match(r"([A-Z]\d)_v([\d.]+)", d["arm"])
    arm, v = m.group(1), float(m.group(2))
    T = np.array([r[:8] for r in d["traj"]], float) if d["traj"] else np.zeros((0, 8))
    B = bounds_for(d["trail_seed"])
    goal = d["goal_len"]; cap = 1.6 * goal / v
    enc = (d.get("dyn") or {}).get("enc") or []
    coll = [bool(e.get("coll")) for e in enc]
    oc = d["outcome"]
    if oc == "success" and d["t"] > cap: oc = "late"
    e = dict(arm=arm, v=v, trail=d["trail_seed"], rep=d["rep"], outcome=oc, success=oc == "success" and not any(coll), t=d["t"],
             prog=d["progress"], fired=[bool(x.get("fired")) for x in enc], coll=coll)
    if len(T) > 20:
        t, x, y, yaw = T[:, 0], T[:, 1], T[:, 2], T[:, 7]
        ex, off, head = B.excess(np.stack([x, y], 1))
        fs = 1.0 / np.median(np.diff(t)); dt = 1.0 / fs
        e["oob_s"] = float(np.sum(ex > 0) * dt); e["oob_s_fp"] = float(np.sum(ex > -0.15) * dt)
        e["oob_n"] = len(intervals(ex > 0, t)); e["oob_max"] = float(max(0.0, ex.max()))
        e["oob_frac"] = float(np.mean(ex > 0))
        k = max(1, int(round(3.0 * fs))); mm = np.convolve(off, np.ones(k) / k, mode="same")
        sl = slice(k // 2, len(off) - k // 2) if len(off) > k + 4 else slice(None)
        e["lat_std"] = float(np.std((off - mm)[sl])); e["off_mean"] = float(np.mean(off)); e["off_abs"] = float(np.mean(np.abs(off)))
        he = np.unwrap(yaw) - np.unwrap(head); he = he - np.round(np.mean(he) / (2 * np.pi)) * 2 * np.pi
        e["yaw_weave"] = float(np.degrees(band(he, fs, 0.2, 1.5)))
        cl = np.array(d.get("cmd_log") or [[0, 0, 0, 0, 0, 0]], float)
        e["wz_cmd_std"] = float(np.std(cl[:, 2])) if len(cl) > 5 else None
    L = d.get("lp") or {}
    vp = d.get("vip") or {}
    e["plan_ms"] = (L["ms"]["plan"] + L["ms"]["post"]) / max(1, L["n"]) if L.get("n") else vp.get("ms", {}).get("vip", 0.0) / max(1, vp.get("n", 1))
    return e


eps, agents = [], {}
for f in args.runs:
    recs = [json.loads(l) for l in open(f) if l.strip()]
    ag = next((r["dyn"]["agents"] for r in recs if r.get("dyn") and r["dyn"].get("agents")), None)
    for d in recs:
        if not re.match(r"[A-Z]\d_v", d["arm"]): continue
        e = episode(d)
        # the dynamic agents are drawn once per job (vipcl --dyn_seed default 7000 + 10 trail + rep0): every env of the job
        e["kinds"] = [a["kind"] for a in ag][:len(e["coll"])] if ag else ["?"] * len(e["coll"])
        eps.append(e)

METRICS = ["success", "oob_s", "oob_n", "oob_s_fp", "oob_max", "lat_std", "yaw_weave", "off_abs", "t_goal", "plan_ms"]


def val(e, m):
    if m == "success": return float(e["success"])
    if m == "t_goal": return e["t"] if e["success"] else None
    return e.get(m)


def boot(pairs, nb=4000, seed=0):
    """pairs: list of (trail, diff) -> mean, 95 % trail-cluster bootstrap CI."""
    if not pairs: return (float("nan"),) * 3
    byt = collections.defaultdict(list)
    for tr, d in pairs: byt[tr].append(d)
    trs = sorted(byt); rng = np.random.default_rng(seed); est = float(np.mean([d for _, d in pairs]))
    bs = []
    for _ in range(nb):
        pick = rng.choice(len(trs), len(trs)); xs = [x for k in pick for x in byt[trs[k]]]
        bs.append(np.mean(xs))
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


out = dict(cells={}, paired={})
lines = ["# planner-eval stage 1", "", f"runs: {len(args.runs)} files, {len(eps)} episodes", ""]
for v in sorted({e["v"] for e in eps}):
    E = [e for e in eps if e["v"] == v]
    arms = sorted({e["arm"] for e in E})
    lines += [f"## v = {v} m/s", "", "| arm | n | success | OOB s / ep | OOB excursions / ep | footprint-over-edge s / ep | max past edge m | lateral std m | yaw weave deg | |offset| m | person coll / enc | ball-cross / enc | ball-stop / enc | median t succ s | plan ms |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        A = [e for e in E if e["arm"] == a]
        f = lambda m: [val(e, m) for e in A if val(e, m) is not None]
        ck = collections.Counter(); cn = collections.Counter()
        for e in A:
            for k_, fi, c_ in zip(e["kinds"], e["fired"], e["coll"]):
                if fi: cn[k_] += 1; ck[k_] += int(c_)
        row = dict(n=len(A), success=float(np.mean(f("success"))), oob_s=float(np.mean(f("oob_s"))), oob_n=float(np.mean(f("oob_n"))),
                   oob_s_fp=float(np.mean(f("oob_s_fp"))), oob_max=float(np.mean(f("oob_max"))), lat_std=float(np.mean(f("lat_std"))),
                   yaw_weave=float(np.mean(f("yaw_weave"))), off_abs=float(np.mean(f("off_abs"))),
                   t_goal=float(np.median(f("t_goal"))) if f("t_goal") else None, plan_ms=float(np.mean(f("plan_ms"))),
                   coll={k_: [ck[k_], cn[k_]] for k_ in cn}, outcomes=dict(collections.Counter(e["outcome"] for e in A)))
        out["cells"][f"{a}_v{v}"] = row
        cs = lambda k_: f"{ck[k_]}/{cn[k_]}" if cn[k_] else "-"
        lines.append(f"| {a} | {row['n']} | {row['success']:.2f} | {row['oob_s']:.2f} | {row['oob_n']:.2f} | {row['oob_s_fp']:.2f} | {row['oob_max']:.2f} | "
                     f"{row['lat_std']:.3f} | {row['yaw_weave']:.2f} | {row['off_abs']:.2f} | {cs('pcross')} | {cs('bcross')} | {cs('bstop')} | "
                     f"{row['t_goal'] if row['t_goal'] is None else round(row['t_goal'], 1)} | {row['plan_ms']:.1f} |")
    lines.append("")
    for ref in (args.ref, args.ref2):
        if ref not in arms: continue
        lines += [f"Paired differences vs {ref} (arm - {ref}; mean [95 % trail-cluster bootstrap CI])", "",
                  "| arm | n pairs | success | OOB s | OOB excursions | lateral std m | yaw weave deg | t succ s |", "|---|---|---|---|---|---|---|---|"]
        R = {(e["trail"], e["rep"]): e for e in E if e["arm"] == ref}
        for a in arms:
            if a == ref: continue
            A = {(e["trail"], e["rep"]): e for e in E if e["arm"] == a}
            ks = sorted(set(A) & set(R)); cells = []
            for m in ("success", "oob_s", "oob_n", "lat_std", "yaw_weave", "t_goal"):
                pr = [(k[0], val(A[k], m) - val(R[k], m)) for k in ks if val(A[k], m) is not None and val(R[k], m) is not None]
                b = boot(pr); out["paired"][f"{a}-{ref}_v{v}_{m}"] = dict(zip(("mean", "lo", "hi"), b), n=len(pr))
                cells.append(f"{b[0]:+.3g} [{b[1]:+.3g}, {b[2]:+.3g}]")
            lines.append(f"| {a} | {len(ks)} | " + " | ".join(cells) + " |")
        lines.append("")
open(args.out + ".md", "w").write("\n".join(lines) + "\n")
json.dump(dict(out, episodes=eps), open(args.out + ".json", "w"), indent=1, default=float)
print("\n".join(lines))
