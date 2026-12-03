#!/usr/bin/env python3
"""whisper-npu (copy of vq-rt-gantt-hs gantt.py: plan from TABDIR, the NPU encoder in the command colour, inset e on the ASR).
vq-rt-gantt-hs: real-time Gantt of one arm's high-rate mode run on the VENTUNO Q (rows A78C 0-3, A55 4-7, GPU, NPU;
colour = task, fixed order; mode switches, deadline misses, sheds; one 100 ms inset per phase). Same style as vq-rt-gantt.
  gantt.py RUN ARM TITLE OUT_PREFIX   (reads RUN/ARM_records.json, RUN/ARM_metrics.json from analyze.py)"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W  # noqa: E402

RUN, ARM, TITLE, OUT = sys.argv[1:5]
R = json.load(open(f"{RUN}/{ARM}_records.json"))
M = json.load(open(f"{RUN}/{ARM}_metrics.json"))
PLAN = json.load(open(f"{os.environ.get('TABDIR', W + '/tabs/rt_npu')}/plan.json"))
# fixed categorical palette (dataviz reference instance, light), assigned by task in a fixed order (as vq-rt-gantt)
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CAT = [("policy", "DiffuseLoco policy (NPU)"), ("depth", "Depth Anything V2 (252x448; hatched: R5 154x266)"),
       ("seg", "CLIPSeg (@160; cross-hatched: R0 @352)"), ("vipl", "ViPlanner"), ("sup", "support net, DINOv2-S trained decoder"),
       ("mpc", "sampling MPC v4m3, CPU+GPU split"),
       ("lang", "command: Whisper ASR (encoder NPU, mel + decoder A78C), Qwen2.5-1.5B parser (NPU), grounding CLIPSeg@352 (hatched)"),
       ("svc", "elevation map / Silero VAD")]
COL = {k: PAL[i] for i, (k, _) in enumerate(CAT)}
CATOF = {"stu": "policy", "da2": "depth", "da2s": "depth", "clips": "seg", "clip": "seg", "vipl": "vipl", "sup": "sup",
         "mpc": "mpc", "asr": "lang", "wenc": "lang", "q": "lang", "qh": "lang", "gnd": "lang", "map": "svc", "vad": "svc"}
HATCH = {"da2s": "////", "gnd": "////", "clip": "xxxx"}
ROWS = ["A78C 0", "A78C 1", "A78C 2", "A78C 3", "A55 4", "A55 5", "A55 6", "A55 7", "GPU", "NPU"]
Y = {r: len(ROWS) - 1 - i for i, r in enumerate(ROWS)}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams["hatch.linewidth"] = 0.6


def rows_of(r):
    c = r["cpus"]
    if 16 in c:
        return ["NPU"]
    rs = [f"A78C {x}" if x < 4 else f"A55 {x}" for x in c]
    return rs + (["GPU"] if r["node"] == "mpc" else [])


def draw(ax, a, b, scale, lw_min=0.0):
    for r in R:
        if r["status"] or r["e"] < a or r["s"] > b:
            continue
        for row in rows_of(r):
            x0 = (max(r["s"], a) - a) * scale
            w = max((min(r["e"], b) - max(r["s"], a)) * scale, lw_min)
            ax.broken_barh([(x0, w)], (Y[row] - 0.36, 0.72), facecolors=COL[CATOF[r["node"]]], edgecolors="none",
                           hatch=HATCH.get(r["node"]), linewidth=0)
    for r in R:
        if r["miss"] and a <= r["e"] <= b:
            ax.plot([(r["e"] - a) * scale], [Y[rows_of(r)[0]] + 0.5], marker="v", ms=4, color=INK, mec="white", mew=0.4, zorder=5)
        if r["shed"] and a <= r["s"] <= b:
            ax.plot([(r["s"] - a) * scale], [Y[rows_of(r)[0]] - 0.55], marker="x", ms=4, color=INK, mew=0.9, zorder=5)
    for g, tab, t in M["switches"]:
        if a < t < b:
            ax.axvline((t - a) * scale, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
    ax.set_yticks([Y[r] for r in ROWS]); ax.set_yticklabels(ROWS, fontsize=7, color=MUTED)
    ax.set_ylim(-0.8, len(ROWS) - 0.4)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(axis="x", colors=MUTED, labelsize=7); ax.tick_params(axis="y", length=0)
    for y in (Y["A55 7"] - 0.5, Y["A78C 3"] - 0.5):
        ax.axhline(y, color=GRID, lw=0.6)


def cfg_label(c):
    r, f, s = c.split("_")[:3]
    return f"{r} {f} Hz" + (f" + support {s[1:]} Hz" if s != "none" else "")


noc = ARM == "noc"
md = PLAN["modes"]
LAB = {"vegetation": cfg_label(md["Vn" if noc else "V"]["planned"]), "people": cfg_label(md["Pn" if noc else "P"]["planned"]),
       "gap": "R2 20 Hz + MPC 50 Hz", "command": "R5 20 Hz + parser"}
PH = M["phases"]
END = PH[-1][2]
fig = plt.figure(figsize=(16, 8.8))
gs = fig.add_gridspec(2, 6, height_ratios=[1.35, 1.0], hspace=0.42, wspace=0.28)
ax = fig.add_subplot(gs[0, :])
draw(ax, 0.0, END, 1.0)
for p, a, b in PH:
    if p in LAB:
        ax.axvspan(a, b, color="#f3f2ee", zorder=0)
        ax.text((a + b) / 2, len(ROWS) - 0.05, LAB[p], ha="center", va="bottom", fontsize=6.5, color=MUTED)
    ax.text((a + b) / 2, len(ROWS) + 0.35, "easy 4 + utt." if p.startswith("easy 4") else p,
            ha="center", va="bottom", fontsize=8, color=INK)
ax.set_xlim(0, END)
ax.set_xlabel("time on the VENTUNO Q (s); a-f: the 100 ms windows below", fontsize=8, color=MUTED, labelpad=16)
ax.text(11.2, Y["A55 6"], "A55 6 / 7: GPU / NPU proxy threads (polling; not traced)", fontsize=6.5, color=MUTED, va="center")
cmd = M["command"]
eou = PH[7][1]
pst = cmd.get("parser_start", 600.0)
INS = [("easy", 1.0), ("vegetation", 3.6), ("people", 6.6), ("gap", 9.6),
       ("command (ASR)", round(eou - 0.005, 3)), ("back to easy", 16.0)]
for i, (lab, a) in enumerate(INS):
    b = a + 0.1
    ax.annotate("abcdef"[i], xy=((a + b) / 2, -0.75), xytext=((a + b) / 2, -1.8), ha="center", fontsize=8, fontweight="bold",
                color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.6), annotation_clip=False)
    axi = fig.add_subplot(gs[1, i])
    draw(axi, a, b, 1e3, lw_min=0.05)
    axi.set_xlim(0, 100); axi.set_xticks([0, 25, 50, 75, 100])
    axi.set_title(f"{'abcdef'[i]}  {lab}: {a:.2f}-{b:.2f} s" if lab.endswith("(ASR)") else f"{'abcdef'[i]}  {lab}: {a:.1f}-{b:.1f} s", loc="left", fontsize=8, color=INK)
    axi.set_xlabel("ms in the window", fontsize=7, color=MUTED)
    if i:
        axi.set_yticklabels([])
h = [Patch(facecolor=COL[k], label=l) for k, l in CAT]
h += [Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="mode switch (table latched)"),
      Line2D([], [], color=INK, marker="v", ls="none", ms=5, label="deadline miss (at the job end)"),
      Line2D([], [], color=INK, marker="x", ls="none", ms=5, mew=1.0, label="job shed by the walker (at the decision)")]
fig.legend(handles=h, ncol=4, loc="upper center", fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.995))
fig.suptitle(TITLE, x=0.01, y=0.915, ha="left", fontsize=10, color=INK)
fig.subplots_adjust(top=0.83, bottom=0.07, left=0.05, right=0.99)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=200)
    print(f"{OUT}.{ext}")
