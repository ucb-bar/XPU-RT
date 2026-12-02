"""plot_hmx_hvx.py OPTDIR OUTDIR: reads OPTDIR/hmx_hvx.json and the traces; HMX vs HVX on the VENTUNO Q NPU per forest_dog network (QNN HTP optrace, one inference each).
  hmx_hvx_share.png     share of each network's NPU execution: HMX only / HMX and HVX together / HVX only / idle
  hmx_hvx_timeline.png  per network, the HMX unit and the four HVX hardware threads over its execution (normalised)"""
import json, os, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O, DEST = sys.argv[1], sys.argv[2]
R = json.load(open(os.path.join(O, "hmx_hvx.json")))
NETS = ["dlm", "yolo", "vipl", "da2", "clip"]
LAB = {"dlm": "Diffusion policy (1 step)", "yolo": "YOLOv8n", "vipl": "ViPlanner", "da2": "Depth Anything V2", "clip": "CLIPSeg"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"hmx_only": "#257de0", "both": "#6a4ce2", "hvx_only": "#f47230", "idle": "#c8c8c8"}
NAME = {"hmx_only": "HMX only", "both": "HMX + HVX together", "hvx_only": "HVX only", "idle": "neither (sync / DMA wait)"}
def style(ax):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2); ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
fig, ax = plt.subplots(figsize=(9.5, 3.4))
for i, m in enumerate(NETS):
    r = R[m]; x = 0
    for k in ("hmx_only", "both", "hvx_only", "idle"):
        w = 100 * r[k + "_ms"] / r["span_ms"]
        ax.barh(i, w, left=x, color=C[k], edgecolor="white", linewidth=1.5, height=0.62, label=NAME[k] if i == 0 else None)
        if w >= 6: ax.text(x + w / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=7.5, color="white" if k != "idle" else INK)
        x += w
ax.set_yticks(range(len(NETS))); ax.set_yticklabels([LAB[m] for m in NETS], fontsize=8.5, color=INK); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("share of the network's NPU execution time, %", fontsize=8.5, color=INK2); style(ax)
ax.set_title("HMX (matrix) and HVX (vector) occupancy inside each network on the VENTUNO Q NPU", loc="left", fontsize=10.5, color=INK, pad=26)
fig.legend(loc="upper left", bbox_to_anchor=(0.13, 0.93), ncol=4, frameon=False, fontsize=8, labelcolor=INK, handlelength=1.1)
fig.savefig(os.path.join(DEST, "hmx_hvx_share.png"), dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig)

# timeline: rows HMX + HVX t0..t3 per network, time normalised to the network's execution
fig, axs = plt.subplots(len(NETS), 1, figsize=(10, 1.25 * len(NETS) + 0.8), gridspec_kw={"hspace": 0.9})
for ax, m in zip(axs, NETS):
    ev = json.load(open(f"{O}/trace_{m}.json"))["traceEvents"]
    X = [e for e in ev if e.get("ph") == "X" and e["pid"] == 0 and e["tid"] in (256, 512, 513, 514, 515)]
    t0 = min(e["ts"] for e in X); span = max(e["ts"] + e["dur"] for e in X) - t0
    rows = {256: 4, 512: 3, 513: 2, 514: 1, 515: 0}
    for tid, y in rows.items():
        segs = [((e["ts"] - t0) / span * 100, e["dur"] / span * 100) for e in X if e["tid"] == tid]
        ax.broken_barh(segs, (y - 0.38, 0.76), facecolors=C["hmx_only"] if tid == 256 else C["hvx_only"], linewidth=0)
    ax.set_yticks(list(rows.values())); ax.set_yticklabels(["HMX", "HVX t0", "HVX t1", "HVX t2", "HVX t3"], fontsize=7, color=INK2)
    ax.set_xlim(0, 100); ax.set_ylim(-0.6, 4.6); style(ax)
    ax.set_title(f"{LAB[m]}   ({R[m]['ops']['hmx'] + R[m]['ops']['hvx']} HTP ops; HMX busy {100*R[m]['hmx_ms']/R[m]['span_ms']:.0f}%, "
                 f"HVX busy {100*R[m]['hvx_ms']/R[m]['span_ms']:.0f}%, both {100*R[m]['both_ms']/R[m]['span_ms']:.0f}%)", loc="left", fontsize=8.5, color=INK)
axs[-1].set_xlabel("% of the network's execution on the NPU (optrace run; absolute times are inflated by tracing)", fontsize=8, color=INK2)
fig.suptitle("Inside each NPU call: the HMX matrix unit and the four HVX vector threads", x=0.01, ha="left", fontsize=11, color=INK)
fig.savefig(os.path.join(DEST, "hmx_hvx_timeline.png"), dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig)
