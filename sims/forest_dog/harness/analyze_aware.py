#!/usr/bin/env python3
"""forest-dyn-aware analysis (PRELIMINARY): stack ablation and compute ladder of the dynamic-obstacle-aware stack.

  analyze_aware.py OUT_PREFIX RUN.jsonl ...  -> OUT_PREFIX.md, OUT_PREFIX.json, OUT_PREFIX_curve.png

Arm names: <stack>_<rung>_<det>_d<det Hz>_L<added det latency ms>_v<speed> (tools/mk_aware_arms.py).
Success, collisions and the avoidable / unavoidable encounter classes follow analyze_dyn.py (forest-dynamic) exactly:
an episode succeeds when it reaches the goal within 1.6 x goal / v with no collision on an avoidable encounter; an
encounter is avoidable when the median over arms of (v x warning time - footprint - agent radius) is at least the
stopping distance at v (median distance from a baseline-gate halt onset at cruise to rest, measured in these runs).
False stop: a stop onset (forward speed limit 0 from the person gate or the obstacle follower) with no dynamic agent's
closest approach to the robot within [onset - 1 s, onset + 3 s].
Paired differences: success against the speed-matched baseline B_R2_n320_d10_L0 on common (trail, rep), 95 % trail-
cluster bootstrap. Utilisation (modelled): NPU = (plan ms x 10 Hz + detector ms x detector Hz) / 1000, detector ms n320 0.565 measured, n640 / s640 / m640 ESTIMATES (GFLOPs-scaled); CPU = measured
host Python ms per call of the aware layers x their call rates / 1000 (one core).
"""
import collections, json, math, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_dyn import wilson, stop_dist, classify, boot_diff      # noqa: E402

PAT = re.compile(r"([BTFA])_(R\d)_(n320|n640|s640|m640)_d(\d+)_L(\d+)_v([\d.]+)")
RUNG_MS = {"R2": 35.0, "R3": 27.2}
DET_MS = {"n320": 0.565, "n640": 2.23, "s640": 7.35, "m640": 20.3}
REFK = ("B", "R2", "n320", 10, 0)


def load(files):
    eps, agents = [], {}
    for f in files:
        recs = [json.loads(l) for l in open(f) if l.strip()]
        for d in recs:
            if d.get("dyn") and d["dyn"].get("agents"):
                agents[(d["trail_seed"], d["rep"], f)] = d["dyn"]["agents"]
        for d in recs:
            m = PAT.match(d["arm"])
            if not m or not d.get("dyn"):
                continue
            ag = agents.get((d["trail_seed"], d["rep"], f))
            st, r, det, hz, lat, v = m.group(1), m.group(2), m.group(3), int(m.group(4)), int(m.group(5)), float(m.group(6))
            enc = d["dyn"]["enc"]; goal = d["goal_len"]; cap = 1.6 * goal / v
            oc = d["outcome"]
            if oc == "success" and d["t"] > cap:
                oc = "late"
            coll = [e["coll"] for e in enc]
            S = (d.get("vip") or {}).get("safety") or {}
            AW = d.get("aware") or {}
            for a_, en in zip(ag or [], enc):
                en["W"] = (en["t_conf_nom"] - en["t_vis"]) if en.get("t_vis") is not None and en.get("t_conf_nom") is not None else None
                en["kind"] = a_["kind"]; en["radius"] = a_["radius"]
            stops = sorted(set((S.get("halt_t") or []) + (AW.get("halt_t") or [])))
            loco_trip = False
            if oc == "fall" and d["trail_seed"] == 31005 and d.get("traj"):      # known Go1 trip spot ~3 m in (C775 / C776)
                loco_trip = float(d["traj"][-1][4]) < 6.0
            eps.append(dict(loco_trip=loco_trip, cmd_log=d.get("cmd_log") or [], halt_t=(S.get("halt_t") or []) if st == "B" else [], stops=stops,
                            arm=d["arm"], cell=(st, r, det, hz, lat), stack=st, rung=r, det=det, hz=hz, lat=lat, v=v,
                            trail=d["trail_seed"], rep=d["rep"], key=(d["trail_seed"], d["rep"]), outcome=oc,
                            success=oc == "success" and not any(coll), t=d["t"], prog=d["progress"], coll=coll,
                            kinds=[a["kind"] for a in ag] if ag else ["?"] * len(enc), enc=enc, agents=ag,
                            halt_s=S.get("halt_s", 0.0) + AW.get("halt_s", 0.0), aw=AW,
                            hit=d.get("hit_kind")))
    return eps


def false_stops(e):
    tm = [en["t_min"] for en in e["enc"] if en.get("fired") and en.get("t_min") is not None]
    return sum(1 for th in e["stops"] if not any(th - 1.0 <= x <= th + 3.0 for x in tm))


def util(cell):
    st, r, det, hz, lat = cell
    if st in ("B", "F"):      # corridor gate: YOLOv8n@320 at the plan rate
        return (RUNG_MS[r] * 10 + DET_MS["n320"] * 10) / 1000.0
    return (RUNG_MS[r] * 10 + DET_MS[det] * hz) / 1000.0


# Combined VENTUNO Q NPU budget (planning cap 0.91), per speed: navigation at max(10, 12.5 v) Hz with the rung's in-walker
# cost (R2 36.3 ms measured in-walker; R3 27.2 x 1.08 assumed walker overhead = 29.4 ms), support net 16.0 ms at 10 v Hz,
# DiffuseLoco student 0.85 ms at 50 Hz (case-study mk_tables costs), person detector at its rate with in-walker cost:
# YOLOv8n@320 1.2 ms (walker profile, measured); n640 / s640 / m640 ESTIMATES scaled by GFLOPs from it (4.75 / 15.6 / 43.1 ms).
CAP = 0.91
NAV_WALK = {"R2": 36.3, "R3": 29.4}
DET_WALK = {"n320": 1.2, "n640": 4.75, "s640": 15.6, "m640": 43.1}
DET_EST = {"n320": "", "n640": " (est.)", "s640": " (est.)", "m640": " (est.)"}


def u_combined(cell, v):
    st, r, det, hz, lat = cell
    nav_hz = max(10.0, 12.5 * v)
    dhz, d = (10, "n320") if st in ("B", "F") else (hz, det)
    parts = dict(nav=NAV_WALK[r] * nav_hz / 1000.0, support=16.0 * 10.0 * v / 1000.0, student=0.85 * 50 / 1000.0,
                 det=DET_WALK[d] * dhz / 1000.0)
    return sum(parts.values()), parts


def cpu_ms_per_s(E):
    """measured host ms per second of robot time, mean over episodes (one core)."""
    out = []
    for e in E:
        A = e["aw"]
        if not A:
            out.append(0.0); continue
        c = A.get("cpu_ms", {}); s = A["spec"]
        T = max(1e-6, e["t"] if np.isfinite(e["t"]) else 100.0)
        out.append(sum(c.values()) / T)
    return float(np.mean(out)) if out else float("nan")


def main():
    out, files = sys.argv[1], sys.argv[2:]
    excl = set()
    if files and files[0].startswith("--exclude="):
        excl = {int(x) for x in files[0].split("=", 1)[1].split(",") if x}; files = files[1:]
    eps = [e for e in load(files) if e["trail"] not in excl]
    SD = stop_dist([e for e in eps if e["stack"] == "B"] or eps)
    for kv in os.environ.get("AW_STOP", "").split(","):      # e.g. AW_STOP=0.8:0.22,1.0:0.27 (forest-dynamic v1 measured, n 194 / 142)
        if ":" in kv:
            v_, d_ = (float(x) for x in kv.split(":"))
            if v_ in SD:
                SD[v_] = dict(n=SD[v_]["n"], d=d_, t=SD[v_]["t"], measured=False)
    classify(eps, SD)
    for e in eps:
        e["fstops"] = false_stops(e)
    cells = collections.defaultdict(list)
    for e in eps:
        cells[e["cell"] + (e["v"],)].append(e)
    speeds = sorted({e["v"] for e in eps})
    hdr = ("| v | arm | NPU util | CPU ms/s | n | success [95 % CI] | diff vs B [95 % CI] | avoidable coll (ep) | person coll (avoid.) "
           "| ball-cross coll | ball-stop coll | stops / ep | false stops / ep | halt s / ep | timeout+late | fall | static obst. | loco trip 31005 "
           "| median t succ s | det delay med s | vel err med m/s |")
    rows = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    J = {}
    order = lambda k: (k[5], "BTFA".index(k[0]), k[1], util(k[:5]), k[4])
    for key in sorted(cells, key=order):
        E = cells[key]; st, r, det, hz, lat, v = key; n = len(E); k_ = sum(e["success"] for e in E); lo, hi = wilson(k_, n)
        ref = {e["key"]: float(e["success"]) for e in cells.get(REFK + (v,), [])}
        me = {e["key"]: float(e["success"]) for e in E}; common = sorted(set(ref) & set(me))
        dtxt = "-"
        if common and key[:5] != REFK:
            dd, dl, dh = boot_diff(me, ref, common); dtxt = f"{dd:+.2f} [{dl:+.2f}, {dh:+.2f}]"
        def kc(kind):
            c = t = 0
            for e in E:
                for kk, en in zip(e["kinds"], e["enc"]):
                    if kk == kind and en.get("avoidable"):
                        t += 1; c += en["coll"]
            return c, t
        pc, bc, sc = kc("pcross"), kc("bcross"), kc("bstop")
        oc = collections.Counter(e["outcome"] for e in E)
        ts = [e["t"] for e in E if e["success"]]
        dd_ = []; ve_ = []
        for e in E:
            A = e["aw"]
            if not A:
                continue
            for j, tdet in (A.get("t_det") or {}).items():
                tv = e["enc"][int(j)].get("t_vis")
                if tv is not None:
                    dd_.append(tdet - tv)
            ve_ += [x[3] for x in A.get("verr") or []]
        u = util(key[:5]); cpu = cpu_ms_per_s(E)
        rows.append(f"| {v} | {st}_{r}_{det}_d{hz}_L{lat}{DET_EST[det] if st in ('T', 'A') else ''} | {u:.3f} | {cpu:.1f} | {n} | {k_ / n:.2f} [{lo:.2f}, {hi:.2f}] | {dtxt} | "
                    f"{sum(any(e['coll_av']) for e in E)}/{n} | {pc[0]}/{pc[1]} | {bc[0]}/{bc[1]} | {sc[0]}/{sc[1]} | "
                    f"{np.mean([len(e['stops']) for e in E]):.1f} | {np.mean([e['fstops'] for e in E]):.1f} | "
                    f"{np.mean([e['halt_s'] for e in E]):.1f} | {oc['timeout'] + oc['late']} | {oc['fall']} | {oc['obstacle']} | {sum(e['loco_trip'] for e in E)} | "
                    f"{np.median(ts) if ts else float('nan'):.1f} | {np.median(dd_) if dd_ else float('nan'):.2f} | "
                    f"{np.median(ve_) if ve_ else float('nan'):.2f} |")
        J["%s_%s_%s_d%d_L%d_v%.1f" % key] = dict(n=n, success=k_, ci=[lo, hi], util=u, cpu_ms_s=cpu, diff=dtxt,
                                                 coll_av_eps=sum(any(e['coll_av']) for e in E), pcross=pc, bcross=bc, bstop=sc,
                                                 stops=float(np.mean([len(e['stops']) for e in E])),
                                                 fstops=float(np.mean([e['fstops'] for e in E])),
                                                 det_delay=dd_, verr_med=float(np.median(ve_)) if ve_ else None,
                                                 eps=[dict(key=e["key"], success=e["success"], outcome=e["outcome"], t=e["t"],
                                                           coll=e["coll"], coll_av=e["coll_av"], stops=e["stops"], fstops=e["fstops"])
                                                      for e in E])
    # collisions by warning-time bin (avoidable + unavoidable), per arm, pooled over speeds
    wb = [(-99, 1.0), (1.0, 2.0), (2.0, 99)]
    arms = sorted({k[:5] for k in cells}, key=lambda k: ("BTFA".index(k[0]), k[1], util(k), k[4]))
    w_rows = ["| kind | W bin | " + " | ".join(f"{a[0]}_{a[1]}_{a[2]}_d{a[3]}_L{a[4]}" for a in arms) + " |", "|" + "---|" * (len(arms) + 2)]
    for kind in ("pcross", "bcross", "bstop"):
        for lo_, hi_ in wb:
            cv = []
            for a in arms:
                c = t = 0
                for v in speeds:
                    for e in cells.get(a + (v,), []):
                        for en in e["enc"]:
                            if en.get("kind") == kind and en.get("fired"):
                                w = en["W"] if en.get("W") is not None else -1.0
                                if lo_ <= w < hi_:
                                    t += 1; c += en["coll"]
                cv.append(f"{c}/{t}" if t else "-")
            lab = f"< {hi_}" if lo_ < -9 else (f">= {lo_}" if hi_ > 9 else f"[{lo_}, {hi_})")
            w_rows.append(f"| {kind} | W {lab} s | " + " | ".join(cv) + " |")
    brows = ["| v | arm | detector | NPU util as simulated | NPU util combined (nav + support + student + det) | det share | within cap 0.91 |",
             "|---|---|---|---|---|---|---|"]
    for key in sorted(cells, key=order):
        st, r, det, hz, lat, v = key
        u, P = u_combined(key[:5], v)
        dl = "n320 @ 10 Hz (plan rate)" if st in ("B", "F") else f"{det}{DET_EST[det]} @ {hz} Hz"
        brows.append(f"| {v} | {st}_{r}_{det}_d{hz}_L{lat} | {dl} | {util(key[:5]):.3f} | {u:.3f} | {P['det']:.3f} | {'yes' if u <= CAP else 'NO'} |")
    sd_txt = "; ".join(f"v {v}: {SD[v]['d']:.2f} m in {SD[v]['t']:.2f} s (n={SD[v]['n']}{'' if SD[v]['measured'] else ', set from forest-dynamic v1'})" for v in SD)
    nav = sum(en.get("avoidable", False) for e in eps for en in e["enc"] if en.get("fired"))
    nall = sum(1 for e in eps for en in e["enc"] if en.get("fired"))
    txt = ("\n".join(rows) + f"\n\nStopping distance (baseline-gate halts): {sd_txt}. Avoidable encounters: {nav}/{nall}.\n\n"
           "Collisions per encounter by warning time W (all encounters, speeds pooled)\n\n" + "\n".join(w_rows) + "\n\n"
           "Combined VENTUNO Q NPU budget (modelled; navigation speed-scaled max(10, 12.5 v) Hz, support 10 v Hz, student 50 Hz; "
           "detector costs for n640 / s640 / m640 are ESTIMATES)\n\n" + "\n".join(brows) + "\n")
    open(out + ".md", "w").write(txt)
    json.dump(dict(cells=J, stop=SD), open(out + ".json", "w"), indent=0, default=str)
    print(txt)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, len(speeds), figsize=(3.6 * len(speeds), 6.4), sharey="row", squeeze=False)
        col = {"n320": "#1b6ca8", "n640": "#2e933c", "s640": "#d1495b", "m640": "#8d6a9f"}
        mk = {5: "o", 10: "s", 20: "^"}
        for c_, v in enumerate(speeds):
            for key, E in cells.items():
                if key[5] != v:
                    continue
                st, r, det, hz, lat = key[:5]; n = len(E); u = util(key[:5])
                k1 = sum(e["success"] for e in E); k2 = sum(any(e["coll_av"]) for e in E)
                for row, k in ((0, k1), (1, k2)):
                    lo, hi = wilson(k, n); ax = axs[row][c_]
                    if st == "A" and lat == 0:
                        ax.errorbar([u + (0.004 if r == "R3" else 0)], [k / n], yerr=[[k / n - lo], [hi - k / n]], fmt=mk.get(hz, "D"),
                                    color=col[det], mfc=col[det] if r == "R2" else "white", ms=6, capsize=2, label=f"A {det} @ {hz} Hz ({r})")
                    elif st != "A":
                        ax.errorbar([u], [k / n], yerr=[[k / n - lo], [hi - k / n]], fmt="*", color={"B": "k", "T": "#e69f00", "F": "#56b4e9"}[st],
                                    ms=9, capsize=2, label=f"{st} (stack ablation)")
                    else:
                        ax.errorbar([u], [k / n], yerr=[[k / n - lo], [hi - k / n]], fmt="x", color="#777777", ms=6, capsize=2,
                                    label="A n320 @ 10 Hz + latency")
            axs[0][c_].set_title(f"v = {v} m/s", fontsize=9)
            axs[1][c_].set_xlabel("modelled NPU utilisation (plan + person detector)")
            for row in (0, 1):
                axs[row][c_].grid(alpha=0.3)
        axs[0][0].set_ylabel("episode success (Wilson 95 %)"); axs[1][0].set_ylabel("episodes with an avoidable collision")
        axs[0][0].set_ylim(-0.05, 1.05); axs[1][0].set_ylim(-0.05, 1.05)
        h, l = axs[0][0].get_legend_handles_labels(); u_ = dict(zip(l, h))
        fig.legend(u_.values(), u_.keys(), fontsize=6, ncol=5, loc="lower center", frameon=False)
        fig.suptitle("Forest trail, dynamic obstacles: aware stack vs compute (sim, PRELIMINARY)", fontsize=9)
        fig.tight_layout(rect=(0, 0.12, 1, 0.96)); fig.savefig(out + "_curve.png", dpi=150)
    except Exception as ex:      # noqa: BLE001
        print("plot skipped:", ex)


if __name__ == "__main__":
    main()
