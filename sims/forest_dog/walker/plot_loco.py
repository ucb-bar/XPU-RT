"""plot_loco.py WORKDIR OUTDIR: forest_dog perception (XPU-RT, YOLO deadline 10 ms) on HTP lane 16 plus the diffusion
policy every 20 ms on HTP lane 17, policy QNN priority 200 (graph yield) vs 100. Writes gantt_loco.png, loco_response.png."""
import csv, glob, os, sys
import numpy as np
import plot as P
import matplotlib.pyplot as plt
W, DEST = sys.argv[1], sys.argv[2]
P.ARMS.clear()
P.ARMS.update({"prio100": ("prio100", ["prio100_r[0-9]"], "Diffusion policy every 20 ms at equal QNN priority (100): waits behind the running network"),
               "prio200": ("prio200", ["prio200_r[0-9]"], "Diffusion policy every 20 ms at QNN priority 200: the NPU yields to it")})
P.LEG = set(P.ALL)
P.LANE_NAME.update({16: "NPU lane 16 (perception)", 17: "NPU lane 17 (policy)"})
P.gantt(["prio100", "prio200"], [100, 101], os.path.join(DEST, "gantt_loco.png"),
        "forest_dog on the VENTUNO Q NPU with the 50 Hz diffusion policy: planned vs measured")


def resp(arm):
    R = {}
    for f in sorted(glob.glob(os.path.join(W, "out", "out", f"{arm}_r[0-9].0.csv"))):
        rows = list(csv.DictReader(open(f))); t0 = int(rows[0]["t0_ns"])
        for r in rows:
            if int(r["epoch"]) < 2: continue
            rel = int(r["epoch"]) * 100 + (int(r["inst"]) * 20 if r["node"] == "loco" else 0)
            R.setdefault(r["node"], []).append((int(r["end_ns"]) - t0) / 1e6 - rel)
    return R


A = {a: resp(a) for a in ("xpurt_y10", "prio100", "prio200")}
names = {"xpurt_y10": "no\npolicy", "prio100": "policy\nprio 100", "prio200": "policy\nprio 200"}
DL = {"loco": 20, "yolo": 10}
fig, axs = plt.subplots(1, 5, figsize=(13, 3.8), gridspec_kw={"wspace": 0.4})
for ax, n in zip(axs, ["loco", "yolo", "clipseg", "da2", "viplanner"]):
    arms = [a for a in A if n in A[a]]
    data = [A[a][n] for a in arms]
    ax.boxplot(data, widths=0.5, whis=(1, 99), showfliers=False, patch_artist=True,
               medianprops={"color": P.INK, "lw": 1.6}, boxprops={"facecolor": P.COLOR[n], "edgecolor": P.COLOR[n]},
               whiskerprops={"color": P.INK2}, capprops={"color": P.INK2})
    d = DL.get(n, 100)
    ax.axhline(d, color=P.INK, lw=1.0, ls=(0, (3, 2)))
    ax.text(0.55, d, f"deadline {d} ms", ha="left", va="bottom", fontsize=7, color=P.INK2)
    for i, v in enumerate(data):
        v = np.array(v); m = int((v > d).sum())
        ax.text(i + 1, np.percentile(v, 99), f" {np.median(v):.1f}" + (f"\n {m} miss" if m else ""), ha="left", va="bottom", fontsize=7, color=P.INK)
    ax.set_xticks(range(1, len(arms) + 1)); ax.set_xticklabels([names[a] for a in arms], fontsize=7, color=P.INK2)
    ax.set_title(P.LABEL[n], loc="left", fontsize=9.5, color=P.INK)
    ax.set_ylim(0, max(max(max(v) for v in data), d) * 1.18)
    P.style(ax); ax.grid(axis="y", color=P.GRID, lw=0.8); ax.grid(axis="x", visible=False)
axs[0].set_ylabel("response time, ms (job end - release)", fontsize=8.5, color=P.INK2)
fig.suptitle("Response time with the 50 Hz diffusion policy on the NPU (boxes p25-p75, whiskers p1-p99, label: median and misses)",
             x=0.01, ha="left", fontsize=10, color=P.INK)
fig.savefig(os.path.join(DEST, "loco_response.png"), dpi=160, bbox_inches="tight", facecolor="white")
