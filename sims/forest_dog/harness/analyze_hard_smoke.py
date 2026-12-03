#!/usr/bin/env python3
"""hard-smoke forest speed sweep (2026-12-02, PRELIMINARY): per cell (rung, plan rate, commanded speed) outcome counts.

  analyze_hard_smoke.py OUT_PREFIX RUN.jsonl ...  -> OUT_PREFIX.md (table), OUT_PREFIX.json, OUT_PREFIX.png

Arm names are <rung>_h<hz>_v<speed> (arms/hard_smoke_speed.json). Outcomes as the harness; "fall" = locomotion failure.
Speed-normalised time cap: a success later than cap_08 * max(1, 0.8 / v) counts as "late" (cap_08 = the held-out
study's per-trail cap at 0.8 m/s, jobs/chain_test.txt); the job's own cap is 1.6 x cap_08 so 0.5 m/s can finish.
"""
import json, re, sys, collections
import numpy as np

CAP08 = {}
for ln in open(__file__.rsplit("/harness/", 1)[0] + "/jobs/chain_test.txt"):
    w = ln.split()
    if "--people" in w and w[w.index("--people") + 1] == "0":
        CAP08[int(w[w.index("--trail_seed") + 1])] = float(w[w.index("--episode_s") + 1])

out, files = sys.argv[1], sys.argv[2:]
cells = collections.defaultdict(list)
for f in files:
    for ln in open(f):
        d = json.loads(ln)
        m = re.match(r"(R\d)_h(\d+)_v([\d.]+)", d["arm"])
        rung, hz, v = m.group(1), int(m.group(2)), float(m.group(3))
        cap = CAP08[d["trail_seed"]] * max(1.0, 0.8 / v)
        oc = d["outcome"]
        if oc == "success" and d["t"] > cap:
            oc = "late"
        cl = np.array(d["cmd_log"], float)
        mov = cl[:, 1] > 0.05 if len(cl) else np.zeros(0, bool)
        vmeas = float(cl[mov, 4].mean()) if mov.any() else float("nan")
        vcmd = float(cl[mov, 1].mean()) if mov.any() else float("nan")
        prog_m = d["progress"] * d["trail_len"]
        lat = d.get("vip", {}).get("lat_applied_ms") or []
        cells[(rung, hz, v)].append(dict(trail=d["trail_seed"], outcome=oc, raw=d["outcome"], t=d["t"], prog=d["progress"],
                                         v_avg=prog_m / max(d["t"], 1e-6), vmeas=vmeas, vcmd=vcmd, xte=d.get("xte_mean"),
                                         lat=float(np.median(lat)) if lat else None, hit=d.get("hit_kind"),
                                         trot_s=d["skill_t"].get("trot", 0), curve_s=d["skill_t"].get("curve", 0),
                                         turn_s=d["skill_t"].get("turn", 0)))

KINDS = ["success", "late", "obstacle", "ground", "off_trail", "fall", "timeout"]
rows, J = [], {}
hdr = ("| rung | plan Hz | modelled plan delay ms | v cmd m/s | n | success | late | obstacle | ground | off-trail | fall (loco) "
       "| timeout | other | mean progress | v_avg (progress / t) m/s | measured vx while moving m/s | xte m |")
rows.append(hdr); rows.append("|" + "|".join(["---"] * (hdr.count("|") - 1)) + "|")
for key in sorted(cells, key=lambda k: (k[2], k[0], k[1])):
    E = cells[key]; c = collections.Counter(e["outcome"] for e in E)
    other = len(E) - sum(c[k] for k in KINDS)
    lat = [e["lat"] for e in E if e["lat"] is not None]
    vs = [e["v_avg"] for e in E if e["outcome"] == "success"]
    rows.append(f"| {key[0]} | {key[1]} | {np.median(lat) if lat else float('nan'):.0f} | {key[2]} | {len(E)} | "
                + " | ".join(str(c[k]) for k in KINDS) + f" | {other} | {np.mean([e['prog'] for e in E]):.2f} | "
                f"{np.mean(vs) if vs else float('nan'):.2f} | {np.nanmean([e['vmeas'] for e in E]):.2f} | "
                f"{np.nanmean([e['xte'] or np.nan for e in E]):.2f} |")
    J["%s_h%d_v%.1f" % key] = E
open(out + ".md", "w").write("\n".join(rows) + "\n")
json.dump(J, open(out + ".json", "w"), indent=0)
print("\n".join(rows))

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for (r, hz), col, mk in ((("R0", 10), "#1b6ca8", "o"), (("R2", 10), "#d1495b", "s"), (("R2", 20), "#2e933c", "^")):
        xs = sorted({k[2] for k in cells if k[:2] == (r, hz)})
        ys = [np.mean([e["outcome"] == "success" for e in cells[(r, hz, x)]]) for x in xs]
        ns = [len(cells[(r, hz, x)]) for x in xs]
        ax.plot(xs, ys, marker=mk, color=col, label=f"{r} @ {hz} Hz")
        for x, y, n in zip(xs, ys, ns):
            ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(0, 6), fontsize=7, ha="center", color=col)
    ax.set_xlabel("commanded speed (m/s)"); ax.set_ylabel("success rate"); ax.set_ylim(-0.05, 1.1)
    ax.set_title("Forest trail, ViPlanner + DiffuseLoco student (sim, PRELIMINARY smoke)", fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(out + ".png", dpi=150)
except Exception as ex:      # noqa: BLE001
    print("plot skipped:", ex)
