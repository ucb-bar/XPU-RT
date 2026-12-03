#!/usr/bin/env python3
"""forest-dynamic analysis (PRELIMINARY): rung x plan rate x speed cells with dynamic obstacles (vip_dyn.py).

  analyze_dyn.py OUT_PREFIX RUN.jsonl ...  -> OUT_PREFIX.md, OUT_PREFIX.json, OUT_PREFIX_value.png, OUT_PREFIX_tau.png

Arm names are <rung>_h<hz>_v<speed> (tools/mk_dyn_arms.py). An episode is a success when the harness outcome is
success, no dynamic agent came within the robot footprint (vip_dyn clearance < 0) and t <= cap(v) = 1.6 * goal / v.
Wilson 95 % intervals per cell; paired differences against the cell's speed-matched reference arm (default R0_h10)
with a 95 % trail-cluster bootstrap. NPU utilisation = modelled plan latency x plan rate.
"""
import collections, json, math, re, sys
import numpy as np

REF = "R0_h10"
NPU = {"R0": 60.0, "R2": 35.0, "R5": 21.3, "G2": 12.8}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load(files):
    eps, agents = [], {}
    for f in files:
        recs = [json.loads(l) for l in open(f) if l.strip()]
        for d in recs:
            if d.get("dyn") and d["dyn"].get("agents"):
                agents[(d["trail_seed"], d["rep"], f)] = d["dyn"]["agents"]
        for d in recs:
            m = re.match(r"([RG]\d)_h(\d+)_v([\d.]+)", d["arm"])
            if not m or not d.get("dyn"):
                continue
            ag = agents.get((d["trail_seed"], d["rep"], f))
            r, hz, v = m.group(1), int(m.group(2)), float(m.group(3))
            enc = d["dyn"]["enc"]
            goal = d["goal_len"]; cap = 1.6 * goal / v
            coll = [e["coll"] for e in enc]
            kinds = [a["kind"] for a in ag] if ag else ["?"] * len(enc)
            oc = d["outcome"]
            if oc == "success" and d["t"] > cap:
                oc = "late"
            ok = oc == "success" and not any(coll)
            S = (d.get("vip") or {}).get("safety") or {}
            eps.append(dict(arm=d["arm"], rung=r, hz=hz, v=v, trail=d["trail_seed"], rep=d["rep"], key=(d["trail_seed"], d["rep"]),
                            outcome=oc, success=ok, t=d["t"], prog=d["progress"], coll=coll, kinds=kinds, enc=enc, agents=ag,
                            halts=S.get("halts", 0), halt_s=S.get("halt_s", 0.0), slow_s=S.get("slow_s", 0.0),
                            lat=float(np.median((d.get("vip") or {}).get("lat_applied_ms") or [np.nan])),
                            fear=(d.get("vip") or {}).get("fear_max"), hit=d.get("hit_kind")))
    return eps


def boot_diff(A, B, keys, nb=4000, seed=0):
    """paired success difference A - B over common episode keys, trail-cluster bootstrap."""
    tr = sorted({k[0] for k in keys}); byt = collections.defaultdict(list)
    for k in keys:
        byt[k[0]].append(A[k] - B[k])
    rng = np.random.default_rng(seed); est = np.mean([A[k] - B[k] for k in keys])
    bs = []
    for _ in range(nb):
        s = rng.choice(len(tr), len(tr)); vals = [x for j in s for x in byt[tr[j]]]
        bs.append(np.mean(vals))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    out, files = sys.argv[1], sys.argv[2:]
    eps = load(files)
    cells = collections.defaultdict(list)
    for e in eps:
        cells[(e["rung"], e["hz"], e["v"])].append(e)
    rows = []
    hdr = ("| v m/s | rung | Hz | NPU util | n | success [95 % CI] | diff vs R0@10 [95 % CI] | any coll | person coll | ball-cross coll "
           "| ball-stop coll | min clear person / ball median m | near miss < 0.3 m | safety stops / ep | halt s / ep | fall | timeout+late "
           "| static obstacle | median t success s |")
    rows += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    J = {}
    for key in sorted(cells, key=lambda k: (k[2], -NPU[k[0]] * k[1] / 1000.0)):
        E = cells[key]; r, hz, v = key; n = len(E); k_ = sum(e["success"] for e in E)
        lo, hi = wilson(k_, n)
        ref = {e["key"]: float(e["success"]) for e in cells.get((REF.split("_h")[0], int(REF.split("_h")[1]), v), [])}
        me = {e["key"]: float(e["success"]) for e in E}
        common = sorted(set(ref) & set(me))
        dtxt = "-"
        if common and (r, hz) != (REF.split("_h")[0], int(REF.split("_h")[1])):
            dd, dl, dh = boot_diff(me, ref, common)
            dtxt = f"{dd:+.2f} [{dl:+.2f}, {dh:+.2f}]"
        def kc(kind):
            c = t = 0
            for e in E:
                for kk, cc in zip(e["kinds"], e["coll"]):
                    if kk == kind:
                        t += 1; c += cc
            return f"{c}/{t}"
        mcp = [en["min_clear"] for e in E for kk, en in zip(e["kinds"], e["enc"]) if kk == "pcross" and en["min_clear"] is not None]
        mcb = [en["min_clear"] for e in E for kk, en in zip(e["kinds"], e["enc"]) if kk != "pcross" and en["min_clear"] is not None]
        allmc = mcp + mcb
        nm = sum(0 <= x < 0.3 for x in allmc)
        oc = collections.Counter(e["outcome"] for e in E)
        ts = [e["t"] for e in E if e["success"]]
        util = NPU[r] * hz / 1000.0
        rows.append(f"| {v} | {r} | {hz} | {util:.2f} | {n} | {k_ / n:.2f} [{lo:.2f}, {hi:.2f}] | {dtxt} | "
                    f"{sum(any(e['coll']) for e in E)}/{n} | {kc('pcross')} | {kc('bcross')} | {kc('bstop')} | "
                    f"{np.median(mcp) if mcp else float('nan'):.2f} / {np.median(mcb) if mcb else float('nan'):.2f} | {nm}/{len(allmc)} | "
                    f"{np.mean([e['halts'] for e in E]):.1f} | {np.mean([e['halt_s'] for e in E]):.1f} | {oc['fall']} | "
                    f"{oc['timeout'] + oc['late']} | {oc['obstacle']} | {np.median(ts) if ts else float('nan'):.1f} |")
        J["%s_h%d_v%.1f" % key] = dict(n=n, success=k_, ci=[lo, hi], util=util, diff=dtxt,
                                       eps=[{kk: vv for kk, vv in e.items() if kk not in ("agents",)} for e in E])
    # per-encounter collision vs timing (pcross / bcross: tau s; bstop: D m), pooled over speeds, per rung x rate
    enc_rows = ["| kind | timing bin | " + " | ".join(f"{r}@{hz}" for r, hz in sorted({(k[0], k[1]) for k in cells}, key=lambda x: (-NPU[x[0]] * x[1], x)))
                + " |"]
    rh = sorted({(k[0], k[1]) for k in cells}, key=lambda x: (-NPU[x[0]] * x[1], x))
    enc_rows.append("|" + "---|" * (len(rh) + 2))
    bins = {"pcross": [0, 0.5, 1.0, 1.5, 2.0], "bcross": [0, 0.5, 1.0, 1.5, 2.0], "bstop": [2.0, 2.5, 3.0, 3.5, 4.0]}
    for kind, B in bins.items():
        for lo_, hi_ in zip(B[:-1], B[1:]):
            cellv = []
            for (r, hz) in rh:
                c = t = 0
                for e in eps:
                    if (e["rung"], e["hz"]) != (r, hz) or not e["agents"]:
                        continue
                    for a, en in zip(e["agents"], e["enc"]):
                        if a["kind"] != kind or not en["fired"]:
                            continue
                        x = a.get("tau") if kind != "bstop" else a.get("D")
                        if lo_ <= x < hi_ or (hi_ == B[-1] and x == hi_):
                            t += 1; c += en["coll"]
                cellv.append(f"{c}/{t}" if t else "-")
            enc_rows.append(f"| {kind} | [{lo_}, {hi_}) | " + " | ".join(cellv) + " |")
    txt = "\n".join(rows) + "\n\nCollisions per encounter by timing (all speeds pooled; pcross / bcross: tau s before the robot; bstop: rest distance D m)\n\n" + "\n".join(enc_rows) + "\n"
    open(out + ".md", "w").write(txt)
    json.dump(J, open(out + ".json", "w"), indent=0, default=str)
    print(txt)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        speeds = sorted({k[2] for k in cells})
        fig, axs = plt.subplots(1, len(speeds), figsize=(3.6 * len(speeds), 3.4), sharey=True, squeeze=False)
        col = {"R0": "#1b6ca8", "R2": "#d1495b", "R5": "#2e933c", "G2": "#8d6a9f"}
        mk = {5: "o", 10: "s", 20: "^"}
        for ax, v in zip(axs[0], speeds):
            for (r, hz, vv), E in cells.items():
                if vv != v:
                    continue
                k_ = sum(e["success"] for e in E); n = len(E); lo, hi = wilson(k_, n); u = NPU[r] * hz / 1000.0
                ax.errorbar([u], [k_ / n], yerr=[[k_ / n - lo], [hi - k_ / n]], fmt=mk[hz], color=col[r], ms=6, capsize=2,
                            label=f"{r} @ {hz} Hz")
            ax.set_title(f"v = {v} m/s", fontsize=9); ax.set_xlabel("NPU utilisation (plan latency x rate)")
            ax.set_xlim(0, 0.8); ax.grid(alpha=0.3)
        axs[0][0].set_ylabel("episode success (Wilson 95 %)"); axs[0][0].set_ylim(-0.05, 1.05)
        h, l = axs[0][0].get_legend_handles_labels(); u_ = dict(zip(l, h))
        fig.legend(u_.values(), u_.keys(), fontsize=7, ncol=6, loc="lower center", frameon=False)
        fig.suptitle("Forest trail with crossing pedestrians and rolling balls (sim, PRELIMINARY)", fontsize=9)
        fig.tight_layout(rect=(0, 0.1, 1, 0.95)); fig.savefig(out + "_value.png", dpi=150)
    except Exception as ex:      # noqa: BLE001
        print("plot skipped:", ex)


if __name__ == "__main__":
    main()
